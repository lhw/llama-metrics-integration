"""Data coordinators for the llama.cpp integration."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import timedelta
from typing import Any

import aiohttp
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.update_coordinator import (
    DataUpdateCoordinator,
    UpdateFailed,
)

from .const import (
    CONF_GPU_URL,
    CONF_LLAMA_URL,
    CONF_SCAN_INTERVAL,
    DEFAULT_SCAN_INTERVAL,
    NO_MODEL,
    PATH_METRICS,
    PATH_MODELS,
    PATH_PROPS,
    PATH_SLOTS,
)

LOGGER = logging.getLogger(__package__)

# `sock_connect` is kept short so a suspended/offline host is detected quickly
# instead of waiting out the full response timeout on every probe.
CLIENT_TIMEOUT = aiohttp.ClientTimeout(total=10, sock_connect=3)

# A single prometheus sample line: `name{labels} value [timestamp]`.
_PROM_LINE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{[^}]*\})?\s+(?P<value>\S+)"
)


# Throughput gauge -> the (tokens, seconds) counters it is derived from. Recent
# llama.cpp averages the served gauge over the window between two scrapes, so it
# reads 0 on most polls, and any other scraper steals the sample.
_RATES = {
    "llamacpp:prompt_tokens_seconds": (
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_seconds_total",
    ),
    "llamacpp:predicted_tokens_seconds": (
        "llamacpp:tokens_predicted_total",
        "llamacpp:tokens_predicted_seconds_total",
    ),
}


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse prometheus text into ``{full_key: value}``.

    ``full_key`` is the metric name, or ``name{labels}`` when the sample carries
    labels, so each labelled series is kept as its own key.
    """
    metrics: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE.match(line)
        if not match:
            continue
        name = match.group("name")
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        labels = match.group("labels")
        metrics[name if labels is None else f"{name}{labels}"] = value
    return metrics


def split_metric_key(key: str) -> tuple[str, dict[str, str]]:
    """Split a metric full_key into ``(name, {label: value})``."""
    if "{" not in key:
        return key, {}
    name, _, rest = key.partition("{")
    labels: dict[str, str] = {}
    for part in rest.rstrip("}").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            labels[k.strip()] = v.strip().strip('"')
    return name, labels


def is_router_props(props: Any) -> bool:
    """Whether a ``/props`` payload comes from a router-mode server."""
    return isinstance(props, dict) and props.get("role") == "router"


def loaded_models(payload: Any) -> list[str]:
    """IDs of the models a router currently holds in memory."""
    if not isinstance(payload, dict):
        return []
    return [
        model["id"]
        for model in payload.get("data", [])
        if (model.get("status") or {}).get("value") in ("loaded", "sleeping")
    ]


class _BaseCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Shared aiohttp plumbing and offline backoff for both coordinators."""

    # A suspended/offline host is probed at most once per this many seconds.
    MAX_RETRY_AFTER = 300.0

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        name: str,
        scan_interval: int,
    ) -> None:
        super().__init__(
            hass,
            LOGGER,
            config_entry=entry,
            name=name,
            update_interval=timedelta(seconds=scan_interval),
        )
        self.session = async_get_clientsession(hass)
        self._base_interval = float(scan_interval)
        self._fail_streak = 0

    def _next_retry_after(self) -> float:
        """Growing (capped) delay for the next probe while the host is unreachable."""
        self._fail_streak += 1
        delay = self._base_interval * 2 ** (self._fail_streak - 1)
        return min(self.MAX_RETRY_AFTER, delay)

    def _note_success(self) -> None:
        """Reset the backoff once the host is reachable again."""
        self._fail_streak = 0

    async def _async_get_text(self, url: str) -> str:
        try:
            async with self.session.get(url, timeout=CLIENT_TIMEOUT) as resp:
                resp.raise_for_status()
                text = await resp.text()
        except (TimeoutError, aiohttp.ClientError) as err:
            raise UpdateFailed(
                f"Error communicating with {url}: {err}",
                retry_after=self._next_retry_after(),
            ) from err
        self._note_success()
        return text

    async def _async_get_json_optional(
        self, url: str, params: dict[str, str] | None = None
    ) -> Any:
        """Fetch JSON, returning ``None`` instead of failing on any error.

        ``/slots`` is a list and the rest are dicts; callers filter by type.
        """
        try:
            async with self.session.get(
                url, params=params, timeout=CLIENT_TIMEOUT
            ) as resp:
                resp.raise_for_status()
                return await resp.json()
        except (TimeoutError, aiohttp.ClientError):
            return None


class LlamaCPPCoordinator(_BaseCoordinator):
    """Poll a llama.cpp server: /metrics, /slots, /props.

    A router-mode server needs ``?model=`` on all three, so the loaded model is
    looked up first. ``autoload=false`` keeps polling from loading or swapping
    models.
    """

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.base_url = entry.data[CONF_LLAMA_URL].rstrip("/")
        scan_interval = entry.options.get(
            CONF_SCAN_INTERVAL,
            entry.data.get(CONF_SCAN_INTERVAL, DEFAULT_SCAN_INTERVAL),
        )
        super().__init__(hass, entry, f"llamacpp {self.base_url}", int(scan_interval))
        self._counters: dict[str, tuple[float, float]] = {}
        self._rates: dict[str, float] = {}
        self.router = False
        self._model: str | None = None

    def _derive_rates(self, metrics: dict[str, float]) -> None:
        """Replace the throughput gauges with the speed of the latest work.

        The last value is held while idle. The first sample, and the first after
        a server restart, is the average since the server started.
        """
        for gauge, (tokens_key, seconds_key) in _RATES.items():
            if not {gauge, tokens_key, seconds_key} <= metrics.keys():
                continue
            tokens, seconds = metrics[tokens_key], metrics[seconds_key]
            last_tokens, last_seconds = self._counters.get(gauge, (0.0, 0.0))
            if tokens < last_tokens or seconds < last_seconds:
                last_tokens = last_seconds = 0.0
                self._rates.pop(gauge, None)
            self._counters[gauge] = (tokens, seconds)
            if tokens > last_tokens and seconds > last_seconds:
                self._rates[gauge] = (tokens - last_tokens) / (seconds - last_seconds)
            metrics[gauge] = self._rates.get(gauge, 0.0)

    async def _async_update_data(self) -> dict[str, Any]:
        base = self.base_url
        if self.router:
            props = await self._async_get_json_optional(base + PATH_PROPS)
            if is_router_props(props):
                self._note_success()
                return await self._async_update_router(props)
            # Unreachable, or restarted as a single-model server.
            self.router = props is None
        # /metrics is required: without it there is nothing to show, so a
        # failure here marks the whole device unavailable.
        try:
            metrics_text = await self._async_get_text(base + PATH_METRICS)
        except UpdateFailed:
            props = await self._async_get_json_optional(base + PATH_PROPS)
            if not is_router_props(props):
                raise
            self.router = True
            self._note_success()
            return await self._async_update_router(props)
        return await self._async_collect(metrics_text, None)

    async def _async_update_router(self, router: dict[str, Any]) -> dict[str, Any]:
        """Collect the data of whichever model the router has loaded."""
        base = self.base_url
        models = await self._async_get_json_optional(base + PATH_MODELS)
        if models is None:
            raise UpdateFailed(
                f"Error communicating with {base}{PATH_MODELS}",
                retry_after=self._next_retry_after(),
            )
        loaded = loaded_models(models)
        idle = {
            "metrics": {},
            "slots": [],
            "props": {
                "role": "router",
                "model_alias": NO_MODEL,
                "build_info": router.get("build_info"),
            },
        }
        if not loaded:
            return idle
        # Stay on the same model while it is loaded (routers may hold several).
        model = self._model if self._model in loaded else loaded[0]
        if model != self._model:
            self._model = model
            self._counters.clear()
            self._rates.clear()
        params = {"model": model, "autoload": "false"}
        try:
            async with self.session.get(
                base + PATH_METRICS, params=params, timeout=CLIENT_TIMEOUT
            ) as resp:
                if resp.status == 400:  # unloaded since /models was read
                    return idle
                resp.raise_for_status()
                metrics_text = await resp.text()
        except (TimeoutError, aiohttp.ClientError) as err:
            raise UpdateFailed(f"Error fetching metrics for {model}: {err}") from err
        return await self._async_collect(metrics_text, params)

    async def _async_collect(
        self, metrics_text: str, params: dict[str, str] | None
    ) -> dict[str, Any]:
        base = self.base_url
        metrics = parse_prometheus(metrics_text)
        self._derive_rates(metrics)

        slots_raw, props = await asyncio.gather(
            self._async_get_json_optional(base + PATH_SLOTS, params),
            self._async_get_json_optional(base + PATH_PROPS, params),
        )
        slots = slots_raw if isinstance(slots_raw, list) else []

        props = props or {}
        if params:
            props = {**props, "role": "router"}
        return {"metrics": metrics, "slots": slots, "props": props}


class GpuCoordinator(_BaseCoordinator):
    """Poll a GPU exporter (single JSON object at the base URL)."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.gpu_url = entry.data[CONF_GPU_URL].rstrip("/")
        scan_interval = entry.options.get(
            CONF_SCAN_INTERVAL,
            entry.data.get(CONF_SCAN_INTERVAL, DEFAULT_SCAN_INTERVAL),
        )
        super().__init__(hass, entry, f"gpu {self.gpu_url}", int(scan_interval))

    async def _async_update_data(self) -> dict[str, Any]:
        try:
            async with self.session.get(self.gpu_url, timeout=CLIENT_TIMEOUT) as resp:
                resp.raise_for_status()
                data = await resp.json()
        except (TimeoutError, aiohttp.ClientError) as err:
            raise UpdateFailed(
                f"Error fetching GPU metrics: {err}",
                retry_after=self._next_retry_after(),
            ) from err
        if not isinstance(data, dict):
            # Host is reachable but sent an unexpected payload; don't back off.
            raise UpdateFailed("Unexpected GPU metrics payload")
        self._note_success()
        return data


def create_coordinators(hass: HomeAssistant, entry: ConfigEntry) -> dict[str, Any]:
    """Build the coordinators for an entry (stored on ``entry.runtime_data``)."""
    data = entry.data
    return {
        "llama": LlamaCPPCoordinator(hass, entry),
        "gpu": GpuCoordinator(hass, entry) if data.get(CONF_GPU_URL) else None,
    }


def host_of(entry: ConfigEntry) -> str:
    """The llama.cpp host (without scheme) used for device identification."""
    return _host_from_url(entry.data[CONF_LLAMA_URL])


def gpu_host_of(entry: ConfigEntry) -> str:
    """The GPU host (without scheme) used for device identification."""
    return _host_from_url(entry.data.get(CONF_GPU_URL, ""))


def _host_from_url(url: str) -> str:
    """Reduce a base URL to ``host:port`` for stable device identifiers."""
    url = url.split("://", 1)[-1]
    return url.split("/", 1)[0]
