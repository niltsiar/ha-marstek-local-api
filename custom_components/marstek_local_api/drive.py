"""Drive mode controller: keeps one battery applying an HA-held grid power setpoint."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

from .api import MarstekCommandSuperseded
from .compatibility import get_base_model
from .const import (
    CONF_DRIVE_MAX_CHARGE,
    CONF_DRIVE_MAX_DISCHARGE,
    CONF_DRIVE_POWER_LIMITS,
    DOMAIN,
    DRIVE_CD_TIME,
    DRIVE_CONFIRM_TIMEOUT,
    DRIVE_DEFAULT_POWER_LIMITS,
    DRIVE_MIN_STEP,
    DRIVE_POWER_LIMITS,
    DRIVE_REFRESH_INTERVAL,
    DRIVE_RELEASE_CD_TIME,
    DRIVE_RELEASE_WAIT,
    MAX_RETRIES,
    MODE_PASSIVE,
    RETRY_DELAY,
)
from .modes import build_drive_config

_LOGGER = logging.getLogger(__name__)


def model_power_limits(device_model: str) -> tuple[int, int]:
    """Return the default (max charge W, max discharge W) for a device model."""
    return DRIVE_POWER_LIMITS.get(get_base_model(device_model or ""), DRIVE_DEFAULT_POWER_LIMITS)


def drive_power_limits(options: dict, device_mac: str, device_model: str) -> tuple[int, int]:
    """Return (max charge W, max discharge W): the entry option, else the model default."""
    charge, discharge = model_power_limits(device_model)
    override = (options.get(CONF_DRIVE_POWER_LIMITS) or {}).get(device_mac) or {}
    return (
        int(override.get(CONF_DRIVE_MAX_CHARGE, charge)),
        int(override.get(CONF_DRIVE_MAX_DISCHARGE, discharge)),
    )


class MarstekDriveController:
    """Apply a grid power setpoint through Passive mode, for one battery.

    The setpoint (+ = discharge to the grid, − = charge) is sent with
    ``ES.SetMode`` Passive on the high-priority queue:

    - at once when it moves by ``DRIVE_MIN_STEP`` W or more from the value
      last accepted (or being sent);
    - otherwise on the refresh, ``DRIVE_REFRESH_INTERVAL`` s after the last
      accepted command (or after a rejected one);
    - at once when polling reads any mode other than Passive while active.

    A battery polled in Passive while Drive is inactive is left alone.
    ``device_coordinator`` owns the battery's API and data;
    ``listen_coordinator`` is the coordinator whose updates carry new polls
    (the system coordinator in multi-device entries).
    """

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        device_coordinator: Any,
        listen_coordinator: Any,
        device_mac: str,
    ) -> None:
        """Initialize the controller (inactive, setpoint 0 W)."""
        self.hass = hass
        self._entry = entry
        self.device_coordinator = device_coordinator
        self.listen_coordinator = listen_coordinator
        self.device_mac = device_mac
        charge, discharge = drive_power_limits(entry.options, device_mac, device_coordinator.device_model)
        self.min_power = -charge
        self.max_power = discharge

        self.active = False
        self.setpoint = 0
        self.accepted_power: int | None = None  # Last value the battery accepted
        self._pending_power: int | None = None  # Value of the send in progress
        self._send_task: asyncio.Task | None = None
        self._send_number = 0  # Of the newest send: two sends can have the same power
        self._mode_changes: dict[asyncio.Task, bool] = {}  # In progress; True: started in Drive
        self._countdown_ends = 0.0  # Loop time until which the last Drive countdown can run
        self._refresh_handle: asyncio.TimerHandle | None = None
        self._last_poll_at: float | None = None
        self._listeners: list[Callable[[], None]] = []
        self._unsub_coordinator: Callable[[], None] | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def async_setup(self) -> None:
        """Start watching polls (and process the data already fetched)."""
        self._unsub_coordinator = self.listen_coordinator.async_add_listener(self._handle_coordinator_update)
        self._handle_coordinator_update()

    def async_shutdown(self) -> None:
        """Stop the controller and stop watching polls (entry unload)."""
        self.stop()
        self.cancel_mode_changes()
        if self._unsub_coordinator is not None:
            self._unsub_coordinator()
            self._unsub_coordinator = None

    def add_listener(self, update_callback: Callable[[], None]) -> Callable[[], None]:
        """Call ``update_callback`` when the active state or setpoint changes."""
        self._listeners.append(update_callback)

        def remove() -> None:
            if update_callback in self._listeners:
                self._listeners.remove(update_callback)

        return remove

    def start(self) -> None:
        """Enter Drive: reset the setpoint to 0 W and send it at once."""
        _LOGGER.info("Entering Drive mode on %s at 0 W", self.device_mac)
        self.setpoint = 0
        self._activate()

    def stop(self) -> None:
        """Leave Drive: stop refreshing and drop the commands in progress."""
        self.cancel_mode_changes(only_leaving=True)
        was_active = self.active
        self.active = False
        self.accepted_power = None
        self._pending_power = None
        self._cancel_refresh()
        if self._send_task is not None and not self._send_task.done():
            self._send_task.cancel()
        self._send_task = None
        if was_active:
            self._countdown_ends = asyncio.get_running_loop().time() + DRIVE_CD_TIME
            _LOGGER.info("Leaving Drive mode on %s", self.device_mac)
            self._notify()

    async def async_set_mode(self, send: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Leave Drive, then run ``send``, which puts the battery in another mode.

        A later Drive command or mode change cancels this one, which would
        overwrite it. A change that leaves Drive also goes on if its caller is
        cancelled: the battery would stay at 0 W.
        """
        self.stop()
        self.cancel_mode_changes()
        leaving = asyncio.get_running_loop().time() < self._countdown_ends
        task = self._entry.async_create_background_task(
            self.hass, self._async_leave(send, leaving), f"{DOMAIN}_set_mode_{self.device_mac}"
        )
        self._mode_changes[task] = leaving
        task.add_done_callback(self._mode_changes.pop)
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            if not leaving:
                task.cancel()
            raise
        if task.cancelled():
            raise HomeAssistantError(f"A newer command replaced the mode change of {self.device_mac}")
        task.result()

    async def _async_leave(self, send: Callable[[], Coroutine[Any, Any, None]], leaving: bool) -> None:
        """End the Passive countdown if one can run, then run ``send``.

        The countdown survives a mode change: when it expires, the battery
        drops to Passive at 0 W, whatever mode was set meanwhile. So a short
        countdown at 0 W replaces it, and runs out before the next mode.
        """
        if leaving:
            await self._async_end_countdown()
            self._countdown_ends = asyncio.get_running_loop().time() + DRIVE_RELEASE_WAIT
            await asyncio.sleep(DRIVE_RELEASE_WAIT)
        await send()

    async def _async_end_countdown(self) -> None:
        config = build_drive_config(0, DRIVE_RELEASE_CD_TIME)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if await self.device_coordinator.api.set_es_mode(config):
                    return
                error = "device rejected the command"
            except Exception as err:  # pylint: disable=broad-except
                error = str(err)
            _LOGGER.warning(
                "Could not end the Drive countdown of %s (attempt %d/%d): %s",
                self.device_mac, attempt, MAX_RETRIES, error,
            )
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_DELAY)
        raise HomeAssistantError(f"{self.device_mac} did not leave Drive mode, its mode is not changed: {error}")

    def cancel_mode_changes(self, only_leaving: bool = False) -> None:
        """Cancel the mode changes in progress; ``only_leaving``: those that began in Drive."""
        for task, leaving in list(self._mode_changes.items()):
            if leaving or not only_leaving:
                task.cancel()

    async def async_drive_at(self, power: int) -> None:
        """Enter or stay in Drive at ``power`` and wait until the battery accepts it.

        Raises if the battery does not accept it in time. Drive stays active
        then, and keeps trying.
        """
        if not self.min_power <= power <= self.max_power:
            raise HomeAssistantError(
                f"{power} W is outside the Drive limits of {self.device_mac} "
                f"({self.min_power} to {self.max_power} W)"
            )
        self.setpoint = power
        self.active = True
        self.cancel_mode_changes()
        self._send_now()
        self._notify()

        task = self._send_task
        await asyncio.wait({task}, timeout=DRIVE_CONFIRM_TIMEOUT)
        if not task.done():
            raise HomeAssistantError(
                f"{self.device_mac} did not answer within {DRIVE_CONFIRM_TIMEOUT} s; "
                f"Drive keeps trying {power} W"
            )
        if task.cancelled():
            raise HomeAssistantError(f"Drive mode was stopped on {self.device_mac}")
        if (accepted := task.result()) is None:
            raise HomeAssistantError(f"A newer setpoint replaced {power} W on {self.device_mac}")
        if not accepted:
            raise HomeAssistantError(f"{self.device_mac} did not accept {power} W; Drive tries again")

    def set_setpoint(self, power: float) -> None:
        """Store a new setpoint; send it at once if it moved enough."""
        power = min(max(int(round(power)), self.min_power), self.max_power)
        self.setpoint = power
        if self.active:
            reference = self._pending_power if self._pending_power is not None else self.accepted_power
            if reference is None or abs(power - reference) >= DRIVE_MIN_STEP:
                self._send_now()
        self._notify()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _activate(self) -> None:
        self.active = True
        self.cancel_mode_changes()
        self.accepted_power = None
        self._send_now()
        self._notify()

    def _notify(self) -> None:
        for update_callback in list(self._listeners):
            update_callback()

    def _send_now(self) -> None:
        """Send the current setpoint; a send in progress is superseded."""
        self._cancel_refresh()
        power = self.setpoint
        self._pending_power = power
        self._send_number += 1
        self._send_task = self._entry.async_create_background_task(
            self.hass,
            self._async_send(power, self._send_number),
            f"{DOMAIN}_drive_{self.device_mac}",
        )

    async def _async_send(self, power: int, send_number: int) -> bool | None:
        """Send ``power``. Return whether it was accepted, or None if replaced."""
        config = build_drive_config(power)
        try:
            accepted = await self.device_coordinator.api.set_es_mode(config, priority=True)
        except MarstekCommandSuperseded:
            return None  # A newer setpoint is being sent
        except Exception as err:  # pylint: disable=broad-except
            _LOGGER.warning("Drive command (%d W) to %s failed: %s", power, self.device_mac, err)
            accepted = False

        if not self.active or send_number != self._send_number:
            return None  # Stopped, or a newer send took over meanwhile
        self._pending_power = None
        self._schedule_refresh()

        if accepted:
            _LOGGER.debug("Drive setpoint %d W accepted by %s", power, self.device_mac)
            self.accepted_power = power
            self._update_cached_mode(config)
        else:
            _LOGGER.warning("Device %s rejected Drive setpoint %d W", self.device_mac, power)
        return accepted

    def _schedule_refresh(self) -> None:
        self._cancel_refresh()
        self._refresh_handle = asyncio.get_running_loop().call_later(DRIVE_REFRESH_INTERVAL, self._refresh)

    def _cancel_refresh(self) -> None:
        if self._refresh_handle is not None:
            self._refresh_handle.cancel()
            self._refresh_handle = None

    def _refresh(self) -> None:
        self._refresh_handle = None
        if self.active and self._pending_power is None:
            self._send_now()

    def _handle_coordinator_update(self) -> None:
        """React to a new ES.GetMode poll (cache-only updates are ignored)."""
        data = self.device_coordinator.data or {}
        polled_at = (getattr(self.device_coordinator, "category_last_updated", None) or {}).get("mode")
        if polled_at is None or polled_at == self._last_poll_at:
            return
        self._last_poll_at = polled_at

        mode = (data.get("mode") or {}).get("mode")

        if self.active and mode != MODE_PASSIVE and self._pending_power is None:
            _LOGGER.warning(
                "%s reports %s while in Drive mode: re-applying Passive at %d W",
                self.device_mac, mode, self.setpoint,
            )
            self._send_now()

    def _update_cached_mode(self, config: dict) -> None:
        """Show Passive in the caches without resetting the polling timers."""
        current = self.device_coordinator.data or {}
        updated = dict(current)
        updated["mode"] = {
            **(current.get("mode") or {}),
            "mode": MODE_PASSIVE,
            "passive_cfg": dict(config["passive_cfg"]),
        }
        self.device_coordinator.data = updated
        self.device_coordinator.async_update_listeners()

        if self.listen_coordinator is not self.device_coordinator:
            system = self.listen_coordinator.data or {}
            devices = dict(system.get("devices") or {})
            devices[self.device_mac] = updated
            self.listen_coordinator.data = {**system, "devices": devices}
            self.listen_coordinator.async_update_listeners()
