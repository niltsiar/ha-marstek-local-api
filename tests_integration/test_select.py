"""Integration tests for the operating mode select."""
from __future__ import annotations

import asyncio

import pytest
from homeassistant.core import State
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import mock_restore_cache

from tests_integration.conftest import DOMAIN, _setup_entry

# MAC from fixture: ble_mac = bc2a33600dca
_MAC = "bc2a33600dca"
_ENTITY_ID = "select.marstek_venus_a_operating_mode"


def _fake_battery_mode(mock_api, mode: str = "Auto") -> None:
    """Make ES.GetMode report whatever ES.SetMode last applied."""
    current = {"mode": mode}

    async def set_es_mode(config, **kwargs):
        current["mode"] = config["mode"]
        return True

    async def get_es_mode(**kwargs):
        return dict(current)

    mock_api.set_es_mode.side_effect = set_es_mode
    mock_api.get_es_mode.side_effect = get_es_mode


@pytest.mark.asyncio
async def test_select_entity_created(hass, config_entry, mock_api):
    """The select is registered and shows the mode the battery reports."""
    _fake_battery_mode(mock_api, "Manual")
    await _setup_entry(hass, config_entry, mock_api)

    registry = er.async_get(hass)
    assert registry.async_get_entity_id("select", DOMAIN, f"{_MAC}_operating_mode") == _ENTITY_ID

    state = hass.states.get(_ENTITY_ID)
    assert state.state == "Programmed"
    assert state.attributes["options"] == ["Auto", "AI", "Programmed", "UPS", "Drive"]
    mock_api.set_es_mode.assert_not_called()


@pytest.mark.asyncio
async def test_select_option_sends_mode(hass, config_entry, mock_api):
    """Selecting UPS sends its config once and the select shows UPS."""
    _fake_battery_mode(mock_api, "Auto")
    await _setup_entry(hass, config_entry, mock_api)

    await hass.services.async_call(
        "select", "select_option", {"entity_id": _ENTITY_ID, "option": "UPS"}, blocking=True
    )
    await hass.async_block_till_done()

    mock_api.set_es_mode.assert_awaited_once_with({"mode": "UPS", "ups_cfg": {"enable": 1}})
    assert hass.states.get(_ENTITY_ID).state == "UPS"
    assert hass.states.get("sensor.marstek_venus_a_operating_mode").state == "UPS"


@pytest.mark.asyncio
async def test_update_in_progress_keeps_the_new_mode(hass, config_entry, mock_api):
    """An update that began before the mode change ends after it, without a mode poll."""
    _fake_battery_mode(mock_api, "Passive")
    await _setup_entry(hass, config_entry, mock_api)
    coordinator = hass.data[DOMAIN][config_entry.entry_id]["coordinator"]
    es_status, answer = mock_api.get_es_status.return_value, asyncio.Event()

    async def late_answer(**kwargs):
        await answer.wait()
        return es_status

    mock_api.get_es_status.side_effect = late_answer
    calls = mock_api.get_es_status.await_count
    mode_polls = mock_api.get_es_mode.await_count
    update = asyncio.ensure_future(coordinator.async_refresh())
    while mock_api.get_es_status.await_count == calls:
        await asyncio.sleep(0)

    mock_api.get_es_status.side_effect = None
    change = asyncio.ensure_future(hass.services.async_call(
        "select", "select_option", {"entity_id": _ENTITY_ID, "option": "Auto"}, blocking=True
    ))
    while not mock_api.set_es_mode.await_count:
        await asyncio.sleep(0)
    answer.set()
    await asyncio.gather(update, change)
    await hass.async_block_till_done()

    assert mock_api.get_es_mode.await_count == mode_polls
    assert hass.states.get(_ENTITY_ID).state == "Auto"
    assert hass.states.get("sensor.marstek_venus_a_operating_mode").state == "Auto"


@pytest.mark.asyncio
@pytest.mark.parametrize("last_state", ["Programmed", "unknown"])
async def test_restart_leaves_the_mode_of_the_battery(hass, config_entry, mock_api, last_state):
    """After a restart the select follows the battery and sends nothing."""
    mock_restore_cache(hass, [State(_ENTITY_ID, last_state)])
    _fake_battery_mode(mock_api, "Auto")

    await _setup_entry(hass, config_entry, mock_api)
    await hass.async_block_till_done(wait_background_tasks=True)

    mock_api.set_es_mode.assert_not_called()
    assert hass.states.get(_ENTITY_ID).state == "Auto"
