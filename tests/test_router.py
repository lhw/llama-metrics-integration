"""Router mode: one URL, several models, only the loaded one is polled."""

from __future__ import annotations

import re

import pytest
from aioresponses import aioresponses
from custom_components.llamacpp.const import NO_MODEL
from tests.conftest import (
    GPU_URL,
    LLAMA_URL,
    SAMPLE_GPU,
    SAMPLE_METRICS,
    SAMPLE_PROPS,
    SAMPLE_SLOTS,
    get_state,
)

ROUTER_PROPS = {"role": "router", "model_alias": "llama-server", "build_info": "b13075"}
MODEL = "org/Model-4B-GGUF:Q4_K_M"
MODEL_PROPS = {**SAMPLE_PROPS, "model_alias": MODEL}


def _models(loaded: str | None) -> dict:
    return {
        "data": [
            {
                "id": name,
                "status": {"value": "loaded" if name == loaded else "unloaded"},
            }
            for name in (MODEL, "org/Other:Q4_K_M")
        ]
    }


class Router:
    """Mocked router whose loaded model can be changed between polls."""

    def __init__(self, mocked: aioresponses, loaded: str | None) -> None:
        self.loaded = loaded
        self.mocked = mocked
        base = re.escape(LLAMA_URL)

        def models(url, **_):
            return self._result(payload=_models(self.loaded))

        mocked.get(f"{LLAMA_URL}/models", callback=models, repeat=True)
        # Per-model endpoints (with query), then the bare router ones.
        mocked.get(re.compile(base + r"/metrics\?.*"), body=SAMPLE_METRICS, repeat=True)
        mocked.get(re.compile(base + r"/slots\?.*"), payload=SAMPLE_SLOTS, repeat=True)
        mocked.get(re.compile(base + r"/props\?.*"), payload=MODEL_PROPS, repeat=True)
        mocked.get(f"{LLAMA_URL}/metrics", status=400, repeat=True)
        mocked.get(f"{LLAMA_URL}/props", payload=ROUTER_PROPS, repeat=True)
        mocked.get(GPU_URL, payload=SAMPLE_GPU, repeat=True)

    @staticmethod
    def _result(**kwargs):
        from aioresponses import CallbackResult

        return CallbackResult(**kwargs)

    def queries(self) -> list[dict]:
        return [
            dict(url.query)
            for (_, url), calls in self.mocked.requests.items()
            for _ in calls
            if url.query
        ]


async def _setup(hass, config_entry):
    config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    return config_entry.runtime_data["llama"]


async def _refresh(hass, coordinator):
    await coordinator.async_refresh()
    await hass.async_block_till_done()


@pytest.fixture
def mocked():
    with aioresponses() as m:
        yield m


async def test_loaded_model_is_polled_without_autoload(hass, config_entry, mocked):
    router = Router(mocked, MODEL)
    coordinator = await _setup(hass, config_entry)

    assert coordinator.router
    assert get_state(hass, "sensor", "model_alias").state == MODEL
    assert get_state(hass, "sensor", "llamacpp:prompt_tokens_total").state == "67837.0"
    assert router.queries()
    assert all(q == {"model": MODEL, "autoload": "false"} for q in router.queries())


async def test_idle_router_is_online_and_gains_entities_later(
    hass, config_entry, mocked
):
    router = Router(mocked, None)
    coordinator = await _setup(hass, config_entry)

    assert coordinator.last_update_success
    assert get_state(hass, "binary_sensor", "online").state == "on"
    assert get_state(hass, "sensor", "model_alias").state == NO_MODEL
    assert get_state(hass, "sensor", "llamacpp:prompt_tokens_total") is None
    assert get_state(hass, "binary_sensor", "slot-0:is_processing") is None
    assert not router.queries()

    router.loaded = MODEL
    await _refresh(hass, coordinator)
    assert get_state(hass, "sensor", "model_alias").state == MODEL
    assert get_state(hass, "sensor", "llamacpp:prompt_tokens_total") is not None
    assert get_state(hass, "binary_sensor", "slot-0:is_processing").state == "on"
    assert get_state(hass, "sensor", "slot-0:n_ctx") is not None

    router.loaded = None
    await _refresh(hass, coordinator)
    assert get_state(hass, "sensor", "model_alias").state == NO_MODEL
    assert get_state(hass, "sensor", "llamacpp:prompt_tokens_total").state == "unknown"
