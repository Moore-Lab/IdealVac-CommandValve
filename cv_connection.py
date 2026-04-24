"""
cv_connection.py

Low-level USB serial connection layer for the Ideal Vacuum CommandValve
(Generation II).

Protocol
--------
  - USB virtual serial port (appears as COMx / ttyUSBx)
  - 9600 baud, 8 data bits, no parity, 1 stop bit, no flow control
  - Commands are plain ASCII terminated with a line feed (\n)
  - Commands are case-sensitive
  - Query commands (pos, temp, err, version, pn, sn, *IDN?, echo?,
    angle-home, homeoffset?, warning, error) always return a reply line.
  - Action commands (ang, open, close, +, -, stop, home, after-home,
    homeoffset, homeonstart, slow, echo, *RST, reset, defaults) return a
    reply only when echo mode is ON.

Echo mode is enabled on connect so every command returns exactly one
response line — either the query value or an echo confirmation code.

Echo codes returned by action commands (when echo is on):
  0 = Command received OK / Success
  1 = Invalid argument
  2 = Missing argument
  3 = Invalid command
  4 = Cannot execute — valve is in an error state
  5 = Warning triggered (check 'warning' command)
  6 = Error triggered   (check 'error'   command)

Date: 2026-04-24
"""

from __future__ import annotations

import threading
import time
from typing import Optional

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


class CommandValveConnection:
    """
    Manages a single USB-serial session with the Ideal Vacuum CommandValve.

    Echo mode is enabled automatically on connect so that every command
    returns one response line.  Echo mode is disabled on disconnect.

    Typical use:
        conn = CommandValveConnection("COM14")
        conn.connect()
        print(conn.query("pos"))       # "45.0"
        conn.send_action("ang 30.0")   # returns 0 on success
        conn.disconnect()

    Context manager:
        with CommandValveConnection("COM14") as conn:
            print(conn.query("version"))
    """

    DEFAULT_BAUDRATE = 9600
    DEFAULT_TIMEOUT  = 3.0    # seconds — normal commands
    HOME_TIMEOUT     = 60.0   # seconds — homing blocks until complete

    def __init__(self, port: str = "COM14",
                 baudrate: int = DEFAULT_BAUDRATE,
                 timeout: float = DEFAULT_TIMEOUT):
        self._port     = port
        self._baudrate = baudrate
        self._timeout  = timeout
        self._ser: Optional[serial.Serial] = None
        self._lock = threading.Lock()

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    @property
    def port(self) -> str:
        return self._port

    @property
    def baudrate(self) -> int:
        return self._baudrate

    # =========================================================================
    # Connection management
    # =========================================================================

    def connect(self, port: Optional[str] = None,
                baudrate: Optional[int] = None) -> bool:
        """
        Open the serial port and enable echo mode.

        Args:
            port:     Override the port set at construction.
            baudrate: Override the baud rate set at construction.

        Returns:
            True if the port opened successfully.
        """
        if not SERIAL_AVAILABLE:
            raise RuntimeError("pyserial not installed — run: pip install pyserial")

        if port:
            self._port = port
        if baudrate:
            self._baudrate = baudrate

        if self.is_connected:
            return True

        try:
            self._ser = serial.Serial(
                self._port,
                baudrate=self._baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                xonxoff=False,
                rtscts=False,
                dsrdtr=False,
                timeout=1.0,   # short timeout for echo setup
            )
            time.sleep(0.2)    # let USB CDC enumerate
            self._ser.reset_input_buffer()

            # Enable echo so every action command returns a reply code.
            # The valve may or may not reply depending on its current echo
            # state; consume whatever arrives within 1 s and move on.
            self._ser.write(b"echo 1\n")
            self._ser.readline()   # discard reply (may be "0" or empty)

            self._ser.timeout = self._timeout  # restore normal timeout
            print(f"Connected to CommandValve on {self._port} at {self._baudrate} baud")
            return True

        except serial.SerialException as e:
            print(f"Connection error: {e}")
            self._ser = None
            return False

    def disconnect(self) -> None:
        """Disable echo mode and close the serial port."""
        if self._ser and self._ser.is_open:
            try:
                # Turn echo off — no reply expected once echo is off
                self._ser.write(b"echo 0\n")
                time.sleep(0.05)
            except Exception:
                pass
            self._ser.close()
        self._ser = None
        print("Disconnected from CommandValve")

    # =========================================================================
    # Raw I/O
    # =========================================================================

    def send(self, command: str, long_timeout: bool = False) -> str:
        """
        Send a command and return the single-line response.

        Thread-safe — acquires an internal lock before touching the port.

        Args:
            command:      Command string without terminator (e.g. "ang 45.0").
            long_timeout: Use HOME_TIMEOUT instead of the default timeout.
                          Required for 'home', 'reset', and '*RST' which block
                          until the homing cycle completes.

        Returns:
            The response line stripped of whitespace.

        Raises:
            RuntimeError: if not connected.
            IOError:      if no response received within the timeout.
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to CommandValve")

        with self._lock:
            prev_timeout = self._ser.timeout
            if long_timeout:
                self._ser.timeout = self.HOME_TIMEOUT
            try:
                self._ser.reset_input_buffer()
                self._ser.write((command + "\n").encode("ascii"))
                raw = self._ser.readline()
            finally:
                self._ser.timeout = prev_timeout

        response = raw.decode("ascii", errors="replace").strip()
        if not response:
            raise IOError(f"No response to command {command!r} — "
                          "check connection and valve power")
        return response

    def query(self, command: str) -> str:
        """Send a query command and return the reply string."""
        return self.send(command)

    def query_float(self, command: str) -> float:
        """Send a query command and return the reply as float."""
        return float(self.query(command))

    def query_int(self, command: str) -> int:
        """Send a query command and return the reply as int."""
        return int(self.query(command))

    def send_action(self, command: str, long_timeout: bool = False) -> int:
        """
        Send an action command and return the echo code (0 = success).

        Args:
            command:      Action command string (e.g. "open", "ang 45.0").
            long_timeout: Pass True for homing commands.

        Returns:
            Echo code (0 = success, 1–6 = error/warning — see module docs).

        Raises:
            RuntimeError, IOError
        """
        raw = self.send(command, long_timeout=long_timeout)
        try:
            return int(raw)
        except ValueError:
            raise IOError(
                f"Expected echo code for {command!r}, got: {raw!r}")

    # =========================================================================
    # Context manager
    # =========================================================================

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False


# =============================================================================
# Standalone test
# =============================================================================

if __name__ == "__main__":
    import sys
    port = sys.argv[1] if len(sys.argv) > 1 else "COM14"

    with CommandValveConnection(port) as conn:
        print(f"Position : {conn.query('pos')}°")
        print(f"Temp     : {conn.query('temp')}°C")
        print(f"Version  : {conn.query('version')}")
        print(f"Part #   : {conn.query('pn')}")
        print(f"Serial # : {conn.query('sn')}")
        print(f"Warning  : {conn.query('warning')}")
        print(f"Error    : {conn.query('error')}")
