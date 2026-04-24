"""
cv_valve.py

Valve motion control and status module for the Ideal Vacuum CommandValve
(Generation II).

Provides:
  - Motion:         open, close, set_angle, step_open, step_close, stop
  - Homing:         home, reset
  - Status queries: position, temperature, deviation, error, warning
  - Configuration:  slow mode, after-home angle
  - Identification: firmware version, part number, serial number

Position convention (from manual):
  0°  — fully closed (butterfly perpendicular to flow, blocks gas)
  90° — fully open   (butterfly parallel to flow, maximum conductance)

Date: 2026-04-24
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from cv_connection import CommandValveConnection


# ---------------------------------------------------------------------------
# Warning register bit definitions (Table in Sec. 4.2.4, p. 27)
# Multiple bits can be set simultaneously — the register is an 8-bit field.
# ---------------------------------------------------------------------------

WARNING_BITS: dict[int, str] = {
    1:  "Excessive power to open during homing",
    2:  "Excessive power to close during homing",
    4:  "Backlash value too high",
    8:  "Not homed this power cycle — positional accuracy may be decreased",
    16: "Detected and corrected a position deviation",
}

# ---------------------------------------------------------------------------
# Error codes (only one stored at a time — cleared by homing)
# ---------------------------------------------------------------------------

ERROR_CODES: dict[int, str] = {
    0: "OK — no error",
    1: "Valve not yet homed successfully",
    2: "Homing failure: failed to open",
    3: "Homing failure: failed to close",
    4: "Homing failure: failed to calibrate position",
    5: "Homing failure: failed to calibrate backlash",
    6: "Homing failure: failed to calibrate speed",
    7: "Motor stalled when opening",
    8: "Motor stalled when closing",
    9: "Over temperature",
}

# Echo codes returned by action commands (when echo mode is on)
ECHO_CODES: dict[int, str] = {
    0: "Success",
    1: "Invalid argument",
    2: "Missing argument",
    3: "Invalid command",
    4: "Cannot execute — valve is in an error state",
    5: "Warning triggered — check warning register",
    6: "Error triggered — check error code",
}


def warning_description(code: int) -> str:
    """Human-readable description for a (possibly combined) warning code."""
    if code == 0:
        return "OK — no warnings"
    parts = [desc for bit, desc in WARNING_BITS.items() if code & bit]
    return "; ".join(parts) if parts else f"Unknown warning code {code}"


def error_description(code: int) -> str:
    """Human-readable description for an error code."""
    return ERROR_CODES.get(code, f"Unknown error code {code}")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ValveStatus:
    """Snapshot of all polled valve state."""
    position_deg: Optional[float] = None   # butterfly angle (°)
    temp_c:       Optional[float] = None   # controller temperature (°C)
    warning_code: Optional[int]   = None   # warning register bitmask
    error_code:   Optional[int]   = None   # current error code
    read_errors:  dict            = field(default_factory=dict)

    @property
    def is_ok(self) -> bool:
        return self.error_code == 0

    @property
    def has_warning(self) -> bool:
        return self.warning_code is not None and self.warning_code != 0

    @property
    def position_pct(self) -> Optional[float]:
        """Butterfly position as 0–100 % of full-open."""
        if self.position_deg is None:
            return None
        return self.position_deg / 90.0 * 100.0

    def __str__(self) -> str:
        parts = []
        if self.position_deg is not None:
            parts.append(f"Position: {self.position_deg:.1f}°")
        if self.temp_c is not None:
            parts.append(f"Temp: {self.temp_c:.1f}°C")
        if self.error_code is not None:
            parts.append(f"Error {self.error_code}: {error_description(self.error_code)}")
        if self.has_warning:
            parts.append(f"Warning {self.warning_code}: "
                         f"{warning_description(self.warning_code)}")
        return "  |  ".join(parts) if parts else "No data"


@dataclass
class ValveInfo:
    """Static identification queried from the valve."""
    firmware_version: Optional[str] = None
    part_number:      Optional[str] = None
    serial_number:    Optional[str] = None
    idn:              Optional[str] = None

    def __str__(self) -> str:
        return (f"P/N: {self.part_number}  "
                f"S/N: {self.serial_number}  "
                f"FW: {self.firmware_version}")


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CommandValve:
    """
    Motion control and status interface for the Ideal Vacuum CommandValve.

    Requires an already-opened CommandValveConnection.

    Example:
        with CommandValveConnection("COM14") as conn:
            valve = CommandValve(conn)
            valve.home()
            valve.set_angle(45.0)
            print(valve.read_status())
    """

    def __init__(self, connection: CommandValveConnection):
        self._conn = connection

    # =========================================================================
    # Internal helper
    # =========================================================================

    def _action(self, command: str, long_timeout: bool = False) -> bool:
        """Send an action command; return True on echo code 0, else log and return False."""
        try:
            code = self._conn.send_action(command, long_timeout=long_timeout)
            if code != 0:
                print(f"[{command!r}] echo code {code}: "
                      f"{ECHO_CODES.get(code, 'unknown')}")
            return code == 0
        except Exception as e:
            print(f"[{command!r}] error: {e}")
            return False

    # =========================================================================
    # Motion commands
    # =========================================================================

    def open(self) -> bool:
        """Move butterfly to fully open (90°). Returns True on success."""
        return self._action("open")

    def close(self) -> bool:
        """Move butterfly to fully closed (0°). Returns True on success."""
        return self._action("close")

    def set_angle(self, angle_deg: float) -> bool:
        """
        Move butterfly to the specified angle.

        Args:
            angle_deg: Target angle 0.0–90.0°.
                       0.0 = fully closed, 90.0 = fully open.

        Returns:
            True if the valve accepted the command.
        """
        angle_deg = max(0.0, min(90.0, float(angle_deg)))
        return self._action(f"ang {angle_deg:.1f}")

    def step_open(self) -> bool:
        """Open butterfly by 1°. Returns False if already at 90°."""
        return self._action("+")

    def step_close(self) -> bool:
        """Close butterfly by 1°. Returns False if already at 0°."""
        return self._action("-")

    def stop(self) -> bool:
        """Stop butterfly motion immediately at its current position."""
        return self._action("stop")

    # =========================================================================
    # Homing
    # =========================================================================

    def home(self) -> bool:
        """
        Run the homing cycle.

        Calibrates motor power, backlash, and the 0° closed position.
        Blocks until the cycle completes (typically 10–30 s).

        Returns:
            True if homing succeeded.
        """
        print("Running homing cycle — this may take up to 30 s…")
        ok = self._action("home", long_timeout=True)
        print("Homing complete." if ok else "Homing failed — check error code.")
        return ok

    def reset(self) -> bool:
        """
        Reboot the valve firmware and run a homing cycle.

        Equivalent to the *RST VISA command.  Blocks until complete.
        """
        print("Resetting valve — this may take up to 30 s…")
        ok = self._action("reset", long_timeout=True)
        print("Reset complete." if ok else "Reset/homing failed — check error code.")
        return ok

    # =========================================================================
    # Status queries
    # =========================================================================

    def get_position(self) -> Optional[float]:
        """Return current butterfly angle in degrees, or None on error."""
        try:
            return self._conn.query_float("pos")
        except Exception:
            return None

    def get_temperature(self) -> Optional[float]:
        """Return controller temperature in °C, or None on error."""
        try:
            return self._conn.query_float("temp")
        except Exception:
            return None

    def get_deviation(self) -> Optional[float]:
        """Return deviation from target angle in degrees, or None on error."""
        try:
            return self._conn.query_float("err")
        except Exception:
            return None

    def get_error_code(self) -> Optional[int]:
        """Return current error code (0 = no error), or None on read failure."""
        try:
            return self._conn.query_int("error")
        except Exception:
            return None

    def get_warning_code(self) -> Optional[int]:
        """Return warning register bitmask (0 = no warnings), or None on failure."""
        try:
            return self._conn.query_int("warning")
        except Exception:
            return None

    def read_status(self) -> ValveStatus:
        """Poll position, temperature, warning, and error; return ValveStatus."""
        status = ValveStatus()
        _queries = [
            ("pos",     "position_deg",  float),
            ("temp",    "temp_c",        float),
            ("warning", "warning_code",  int),
            ("error",   "error_code",    int),
        ]
        for cmd, attr, cast in _queries:
            try:
                setattr(status, attr, cast(self._conn.query(cmd)))
            except Exception as e:
                status.read_errors[attr] = str(e)
        return status

    # =========================================================================
    # Identification
    # =========================================================================

    def read_info(self) -> ValveInfo:
        """Query static identification fields from the valve."""
        info = ValveInfo()
        for cmd, attr in [("version", "firmware_version"),
                           ("pn",     "part_number"),
                           ("sn",     "serial_number"),
                           ("*IDN?",  "idn")]:
            try:
                setattr(info, attr, self._conn.query(cmd))
            except Exception:
                pass
        return info

    # =========================================================================
    # Configuration
    # =========================================================================

    def set_slow_mode(self, enabled: bool) -> bool:
        """
        Enable or disable slow rotation mode.

        When enabled the butterfly moves at just above minimum speed.
        Setting persists through power cycles.
        """
        return self._action(f"slow {1 if enabled else 0}")

    def set_after_home_angle(self, angle_deg: int) -> bool:
        """
        Set the angle the butterfly goes to after each homing cycle.

        Args:
            angle_deg: Integer 0–90.  0 = stay closed (factory default).

        Setting persists through power cycles.
        """
        angle_deg = max(0, min(90, int(angle_deg)))
        return self._action(f"after-home {angle_deg}")

    def get_after_home_angle(self) -> Optional[float]:
        """Return the current after-home angle in degrees."""
        try:
            return self._conn.query_float("angle-home")
        except Exception:
            return None

    def set_home_on_start(self, enabled: bool) -> bool:
        """
        Enable or disable homing when the valve powers on at 0°.

        Default is enabled (1).  Setting persists through power cycles.
        """
        return self._action(f"homeonstart {1 if enabled else 0}")

    def set_defaults(self) -> bool:
        """
        Restore factory defaults:
          echo off, home angle = 0°, slow mode off, push buttons = incremental.
        """
        return self._action("defaults")

    def ramp_to_angle(
        self,
        target_deg: float,
        rate_deg_per_s: float,
        stop_event: threading.Event,
        interval_s: float = 0.1,
        on_update: Optional[Callable[[float], None]] = None,
    ) -> bool:
        """
        Ramp the butterfly to target_deg at rate_deg_per_s.

        Sends ang commands at each interval_s step, computing the commanded
        angle from elapsed time so timing errors do not compound.  Blocks
        until the target is reached or stop_event is set.

        Args:
            target_deg:     Destination angle 0–90°.
            rate_deg_per_s: Speed in °/s (must be > 0).
            stop_event:     Set this threading.Event to cancel early.
            interval_s:     Command update interval in seconds.
            on_update:      Optional callback(cmd_deg) called after each send.

        Returns:
            True if the target was reached, False if cancelled.
        """
        target_deg     = max(0.0, min(90.0, float(target_deg)))
        rate_deg_per_s = max(0.01, float(rate_deg_per_s))

        start = self.get_position()
        if start is None:
            return False

        if abs(target_deg - start) < 0.05:
            return True   # already there

        direction = 1.0 if target_deg > start else -1.0
        t0 = time.monotonic()

        while not stop_event.is_set():
            elapsed   = time.monotonic() - t0
            cmd_angle = start + direction * rate_deg_per_s * elapsed
            cmd_angle = (min(cmd_angle, target_deg) if direction > 0
                         else max(cmd_angle, target_deg))

            self.set_angle(cmd_angle)
            if on_update is not None:
                on_update(cmd_angle)

            if abs(cmd_angle - target_deg) < 0.05:
                break

            # Sleep until next step; wakes immediately if stop_event is set
            next_t = t0 + (elapsed // interval_s + 1) * interval_s
            stop_event.wait(max(0.0, next_t - time.monotonic()))

        return not stop_event.is_set()

    def send_raw(self, command: str) -> str:
        """
        Send an arbitrary raw command string and return the raw response.

        Useful for direct protocol testing.
        """
        return self._conn.send(command)


# =============================================================================
# Standalone test
# =============================================================================

if __name__ == "__main__":
    import sys
    port = sys.argv[1] if len(sys.argv) > 1 else "COM14"

    with CommandValveConnection(port) as conn:
        valve = CommandValve(conn)

        info = valve.read_info()
        print(f"\nValve identification:\n  {info}")

        status = valve.read_status()
        print(f"\nValve status:\n  {status}")
        if status.read_errors:
            print(f"  Read errors: {status.read_errors}")
