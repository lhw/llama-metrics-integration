"""Tests for entry setup/unload and device registration."""

from __future__ import annotations

from aioresponses import aioresponses
from custom_components.llamacpp.const import CONF_LLAMA_URL, DOMAIN
from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry
from tests.conftest import (
    LLAMA_URL,
    SAMPLE_METRICS,
    SAMPLE_PROPS,
    SAMPLE_SLOTS,
    SCOPE,
    get_state,
)


async def test_setup_and_unload(hass, config_entry, mock_endpoints) -> None:
    config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    assert get_state(hass, "sensor", "model_alias") is not None

    assert await hass.config_entries.async_unload(config_entry.entry_id)
    await hass.async_block_till_done()
    assert config_entry.state is ConfigEntryState.NOT_LOADED


async def test_devices_registered(hass, loaded_entry) -> None:
    registry = dr.async_get(hass)
    devices = dr.async_entries_for_config_entry(registry, loaded_entry.entry_id)
    names = {d.name for d in devices}
    # main llama device + one slot subdevice + the GPU device
    assert names == {
        "llama.cpp 192.168.1.197:8001",
        "Slot 0",
        "NVIDIA GeForce RTX 4090",
    }
    main = next(d for d in devices if d.name.startswith("llama.cpp"))
    slot = next(d for d in devices if d.name == "Slot 0")
    assert slot.via_device_id == main.id
    assert main.model == "TestModel-8B"
    assert main.sw_version == "b1234-dirty"


async def test_setup_defers_when_server_down(hass, config_entry) -> None:
    """If the llama server is unreachable at setup, the entry is not set up."""
    config_entry.add_to_hass(hass)
    with aioresponses() as mocked:
        mocked.get(f"{LLAMA_URL}/metrics", status=500)
        assert not await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
    assert get_state(hass, "sensor", "model_alias") is None


async def test_no_gpu_device_when_unconfigured(hass) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="llama-only",
        unique_id="http://10.0.0.5:8001",
        data={CONF_LLAMA_URL: "http://10.0.0.5:8001"},
    )
    entry.add_to_hass(hass)
    with aioresponses() as mocked:
        mocked.get("http://10.0.0.5:8001/metrics", body=SAMPLE_METRICS)
        mocked.get("http://10.0.0.5:8001/slots", payload=SAMPLE_SLOTS)
        mocked.get("http://10.0.0.5:8001/props", payload=SAMPLE_PROPS)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    registry = dr.async_get(hass)
    devices = dr.async_entries_for_config_entry(registry, entry.entry_id)
    names = {d.name for d in devices}
    assert not any(name.startswith("GPU") or "RTX" in name for name in names)
    assert "llama.cpp 10.0.0.5:8001" in names


async def test_two_entries_get_distinct_entities(hass) -> None:
    """Two entries must not collide on unique_id / device binding."""
    entries = {}
    for host in ("10.0.0.5:8001", "10.0.0.6:8001"):
        entry = MockConfigEntry(
            domain=DOMAIN,
            title=host,
            unique_id=f"http://{host}",
            data={CONF_LLAMA_URL: f"http://{host}"},
        )
        entry.add_to_hass(hass)
        with aioresponses() as mocked:
            mocked.get(f"http://{host}/metrics", body=SAMPLE_METRICS, repeat=True)
            mocked.get(f"http://{host}/slots", payload=SAMPLE_SLOTS, repeat=True)
            mocked.get(f"http://{host}/props", payload=SAMPLE_PROPS, repeat=True)
            assert await hass.config_entries.async_setup(entry.entry_id)
            await hass.async_block_till_done()
        entries[host] = entry

    registry = er.async_get(hass)
    entity_ids = {}
    device_ids = {}
    for host, entry in entries.items():
        entity_id = registry.async_get_entity_id(
            "sensor", DOMAIN, f"{host}:model_alias"
        )
        assert entity_id is not None, f"{host} has no model_alias entity"
        reg_entry = registry.async_get(entity_id)
        # The entity belongs to its own entry and its own device.
        assert reg_entry.config_entry_id == entry.entry_id
        entity_ids[host] = entity_id
        device_ids[host] = reg_entry.device_id

    assert len(set(entity_ids.values())) == 2
    assert len(set(device_ids.values())) == 2


async def test_every_entity_unique_id_is_scoped(hass, loaded_entry) -> None:
    """No entity may use an unscoped unique_id (they collide across entries)."""
    registry = er.async_get(hass)
    entries = er.async_entries_for_config_entry(registry, loaded_entry.entry_id)
    assert entries, "no entities registered"
    unscoped = [e.unique_id for e in entries if not e.unique_id.startswith(f"{SCOPE}:")]
    assert not unscoped, f"unscoped unique_ids: {sorted(unscoped)}"


async def test_metric_appearing_later_gets_a_sensor(
    hass, loaded_entry, mock_endpoints
) -> None:
    """A server swap behind the same URL can introduce new metrics."""
    registry = er.async_get(hass)
    unique_id = f"{SCOPE}:llamacpp:prompt_tokens_cached_total"
    assert registry.async_get_entity_id("sensor", DOMAIN, unique_id) is None

    mock_endpoints.clear()
    mock_endpoints.get(
        f"{LLAMA_URL}/metrics",
        body=SAMPLE_METRICS + "llamacpp:prompt_tokens_cached_total 12\n",
        repeat=True,
    )
    mock_endpoints.get(f"{LLAMA_URL}/slots", payload=SAMPLE_SLOTS, repeat=True)
    mock_endpoints.get(f"{LLAMA_URL}/props", payload=SAMPLE_PROPS, repeat=True)
    coordinator = loaded_entry.runtime_data["llama"]
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    await coordinator.async_refresh()  # must not add it twice
    await hass.async_block_till_done()

    entity_id = registry.async_get_entity_id("sensor", DOMAIN, unique_id)
    state = hass.states.get(entity_id)
    assert float(state.state) == 12
    assert state.attributes["state_class"] == "total_increasing"


async def test_throughput_comes_from_counters(
    hass, loaded_entry, mock_endpoints
) -> None:
    """The served gauge is 0 between requests; hold the latest real speed."""
    coordinator = loaded_entry.runtime_data["llama"]
    gauge = "llamacpp:predicted_tokens_seconds"

    async def scrape(tokens: float, seconds: float) -> float:
        mock_endpoints.clear()
        mock_endpoints.get(
            f"{LLAMA_URL}/metrics",
            body=f"{gauge} 0\n"
            f"llamacpp:tokens_predicted_total {tokens}\n"
            f"llamacpp:tokens_predicted_seconds_total {seconds}\n",
        )
        mock_endpoints.get(f"{LLAMA_URL}/slots", payload=SAMPLE_SLOTS)
        mock_endpoints.get(f"{LLAMA_URL}/props", payload=SAMPLE_PROPS)
        await coordinator.async_refresh()
        return coordinator.data["metrics"][gauge]

    assert await scrape(1350, 14.593) == 100  # new work since the last poll
    assert await scrape(1350, 14.593) == 100  # idle: held
    assert await scrape(80, 2) == 40  # restart: average since start
    assert await scrape(0, 0) == 0  # restart with no work yet
