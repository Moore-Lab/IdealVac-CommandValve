"""
cv_controller.py

Unified controller facade for the Ideal Vacuum CommandValve.

Combines connection management and valve control into a single easy-to-use
interface.  Prefer this class for scripts and higher-level programs; use the
lower-level modules directly only when you need fine-grained access.

Example — open valve, throttle to 45°, then close:

    cv = CommandValveController("COM14")
    if cv.connect():
        cv.home()
        cv.set_angle(45.0)
        status = cv.read_status()
        print(f"Position: {status.position_deg:.1f}°")
        cv.close()
        cv.disconnect()

Context manager:

    with CommandValveController("COM14") as cv:
        cv.open()
        print(cv.get_position())

Date: 2026-04-24
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from cv_connection import CommandValveConnection
from cv_valve import (
    CommandValve, ValveStatus, ValveInfo,
    error_description, warning_description,
)


class CommandValveController:
    """
    Unified interface to the Ideal Vacuum CommandValve.

    Public API mirrors CommandValve but also manages the connection lifecycle.
    """

    def __init__(self, port: str = "COM14", baudrate: int = 9600,
                 timeout: float = 3.0):
        self._connection = CommandValveConnection(port, baudrate, timeout)
        self._valve: Optional[CommandValve] = None

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def is_connected(self) -> bool:
        return self._connection.is_connected

    @property
    def port(self) -> str:
        return self._connection.port

    @property
    def valve(self) -> Optional[CommandValve]:
        """Direct access to the underlying CommandValve (if connected)."""
        return self._valve

    @property
    def connection(self) -> CommandValveConnection:
        return self._connection

    # =========================================================================
    # Connection
    # =========================================================================

    def connect(self, port: Optional[str] = None,
                baudrate: Optional[int] = None) -> bool:
        """
        Open the serial connection.

        Returns:
            True if connected successfully.
        """
        if self._connection.connect(port, baudrate):
            self._valve = CommandValve(self._connection)
            return True
        return False

    def disconnect(self) -> None:
        """Close the serial connection."""
        self._connection.disconnect()
        self._valve = None

    # =========================================================================
    # Motion
    # =========================================================================

    def open(self) -> bool:
        """Move butterfly to fully open (90°)."""
        self._require()
        return self._valve.open()

    def close(self) -> bool:
        """Move butterfly to fully closed (0°)."""
        self._require()
        return self._valve.close()

    def set_angle(self, angle_deg: float) -> bool:
        """
        Move butterfly to specified angle (0.0–90.0°).

        0° = closed, 90° = fully open.
        """
        self._require()
        return self._valve.set_angle(angle_deg)

    def step_open(self) -> bool:
        """Open butterfly by 1°."""
        self._require()
        return self._valve.step_open()

    def step_close(self) -> bool:
        """Close butterfly by 1°."""
        self._require()
        return self._valve.step_close()

    def stop(self) -> bool:
        """Stop butterfly motion immediately."""
        self._require()
        return self._valve.stop()

    # =========================================================================
    # Homing
    # =========================================================================

    def home(self) -> bool:
        """Run the homing cycle. Blocks until complete (~10–30 s)."""
        self._require()
        return self._valve.home()

    def reset(self) -> bool:
        """Reboot valve and home. Blocks until complete (~10–30 s)."""
        self._require()
        return self._valve.reset()

    # =========================================================================
    # Status
    # =========================================================================

    def get_position(self) -> Optional[float]:
        """Return current butterfly angle in degrees, or None on error."""
        if not self._valve:
            return None
        return self._valve.get_position()

    def get_temperature(self) -> Optional[float]:
        """Return controller temperature in °C, or None on error."""
        if not self._valve:
            return None
        return self._valve.get_temperature()

    def get_error_code(self) -> Optional[int]:
        """Return current error code (0 = no error), or None on failure."""
        if not self._valve:
            return None
        return self._valve.get_error_code()

    def get_warning_code(self) -> Optional[int]:
        """Return warning register bitmask (0 = no warnings), or None on failure."""
        if not self._valve:
            return None
        return self._valve.get_warning_code()

    def read_status(self) -> ValveStatus:
        """Poll all status fields and return a ValveStatus object."""
        self._require()
        return self._valve.read_status()

    def read_info(self) -> ValveInfo:
        """Query static identification fields (firmware, part #, serial #)."""
        self._require()
        return self._valve.read_info()

    def get_status_dict(self) -> dict:
        """Return a plain dict with the current instrument state."""
        d: dict = {"connected": self.is_connected, "port": self.port}
        if self.is_connected:
            s = self.read_status()
            d.update({
                "position_deg": s.position_deg,
                "temp_c":       s.temp_c,
                "warning_code": s.warning_code,
                "error_code":   s.error_code,
                "is_ok":        s.is_ok,
                "has_warning":  s.has_warning,
            })
        return d

    def print_status(self) -> None:
        """Print a formatted status summary to stdout."""
        s = self.get_status_dict()
        sep = "=" * 50
        print(f"\n{sep}")
        print("CommandValve Status")
        print(sep)
        print(f"Connected : {s['connected']}  ({s['port']})")
        if s["connected"]:
            pos = s["position_deg"]
            if pos is not None:
                print(f"Position  : {pos:.1f}°  ({pos / 90.0 * 100:.0f}% open)")
            else:
                print("Position  : ---")
            temp = s["temp_c"]
            print(f"Temp      : {temp:.1f}°C" if temp is not None else "Temp      : ---")
            err  = s["error_code"]
            warn = s["warning_code"]
            if err is not None:
                print(f"Error     : {err} — {error_description(err)}")
            if warn is not None and warn != 0:
                print(f"Warning   : {warn} — {warning_description(warn)}")
        print(sep)

    # =========================================================================
    # Configuration
    # =========================================================================

    def set_slow_mode(self, enabled: bool) -> bool:
        """Enable or disable slow rotation mode (persists through power cycle)."""
        self._require()
        return self._valve.set_slow_mode(enabled)

    def set_after_home_angle(self, angle_deg: int) -> bool:
        """
        Set the angle the valve returns to after each homing cycle (0–90°).

        Persists through power cycles.
        """
        self._require()
        return self._valve.set_after_home_angle(angle_deg)

    def get_after_home_angle(self) -> Optional[float]:
        """Return the current after-home angle in degrees."""
        if not self._valve:
            return None
        return self._valve.get_after_home_angle()

    def ramp_to_angle(
        self,
        target_deg: float,
        rate_deg_per_s: float,
        stop_event: threading.Event,
        interval_s: float = 0.1,
        on_update: Optional[Callable[[float], None]] = None,
    ) -> bool:
        """
        Ramp butterfly to target_deg at rate_deg_per_s.

        Blocks until the target is reached or stop_event is set.
        Intended to be called from a background thread.

        Returns:
            True if target was reached, False if cancelled.
        """
        self._require()
        return self._valve.ramp_to_angle(
            target_deg, rate_deg_per_s, stop_event,
            interval_s=interval_s, on_update=on_update)

    def send_raw(self, command: str) -> str:
        """Send a raw command string and return the raw response string."""
        self._require()
        return self._valve.send_raw(command)

    # =========================================================================
    # Context manager
    # =========================================================================

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False

    # =========================================================================
    # Internal
    # =========================================================================

    def _require(self) -> None:
        if not self._valve:
            raise RuntimeError("Not connected — call connect() first")


# =============================================================================
# Standalone test
# =============================================================================

if __name__ == "__main__":
    import sys
    port = sys.argv[1] if len(sys.argv) > 1 else "COM14"

    cv = CommandValveController(port)
    print(f"Connecting to CommandValve on {port}…")
    if cv.connect():
        cv.print_status()
        info = cv.read_info()
        print(f"\nIdentification:\n  {info}")
        cv.disconnect()
    else:
        print("Connection failed — check COM port and cable.")
