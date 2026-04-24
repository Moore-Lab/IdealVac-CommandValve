"""
cv_gui.py

Tkinter GUI for the Ideal Vacuum CommandValve (Generation II).

Features
--------
  Control tab:
    - Open / Close / Stop buttons
    - Angle setpoint slider + numeric entry + Go
    - Step ±1° buttons
    - Home and Reset buttons
    - Live position readout with butterfly cross-section visualization
    - Auto-refresh with configurable interval
    - Scrolling position history strip-chart (matplotlib)

  Status & Config tab:
    - Temperature, error code, warning code (with human-readable text)
    - Firmware version, part number, serial number
    - Slow mode toggle
    - After-home angle setpoint
    - Raw serial command entry (type any command, see reply)

Date: 2026-04-24
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Optional

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from cv_controller import CommandValveController
from cv_valve import error_description, warning_description

HISTORY_LEN = 300


# =============================================================================
# Helpers
# =============================================================================

def _position_color(angle: Optional[float]) -> str:
    if angle is None:
        return "gray"
    if angle >= 80.0:
        return "#008800"   # green  — essentially open
    if angle >= 10.0:
        return "#cc7700"   # orange — partially open
    return "#cc0000"       # red    — essentially closed


# =============================================================================
# Connection frame  (identical pattern to the TIC GUI)
# =============================================================================

class ConnectionFrame(ttk.LabelFrame):
    """Top panel: COM port selection, scan, connect / disconnect."""

    def __init__(self, parent, on_connect, on_disconnect):
        super().__init__(parent, text="Connection", padding=10)
        self.on_connect    = on_connect
        self.on_disconnect = on_disconnect
        self._build()

    def _build(self):
        ttk.Label(self, text="COM Port:").grid(
            row=0, column=0, sticky="e", padx=5, pady=4)
        self.port_var = tk.StringVar(value="COM14")
        self.port_entry = ttk.Entry(self, textvariable=self.port_var, width=10)
        self.port_entry.grid(row=0, column=1, sticky="w", padx=5, pady=4)

        self.scan_btn = ttk.Button(self, text="Scan Ports", command=self._scan)
        self.scan_btn.grid(row=0, column=2, padx=5, pady=4)

        ttk.Label(self, text="Baud Rate:").grid(
            row=0, column=3, sticky="e", padx=(15, 5), pady=4)
        self.baud_var = tk.StringVar(value="9600")
        ttk.Combobox(self, textvariable=self.baud_var,
                     values=["9600"], width=8,
                     state="readonly").grid(
            row=0, column=4, sticky="w", padx=5, pady=4)

        self.connect_btn = ttk.Button(
            self, text="Connect", command=self._connect)
        self.connect_btn.grid(row=0, column=5, padx=8, pady=4)

        self.disconnect_btn = ttk.Button(
            self, text="Disconnect", command=self._disconnect, state="disabled")
        self.disconnect_btn.grid(row=0, column=6, padx=5, pady=4)

        self.status_lbl = ttk.Label(self, text="Not connected", foreground="red")
        self.status_lbl.grid(row=0, column=7, padx=15, pady=4, sticky="w")

    def _scan(self):
        self.scan_btn.config(state="disabled")
        self.status_lbl.config(text="Scanning…", foreground="orange")
        self.update()

        def _do():
            try:
                import serial.tools.list_ports
                ports = [p.device for p in serial.tools.list_ports.comports()]
            except Exception:
                ports = []
            self.after(0, lambda: self._scan_done(ports))

        threading.Thread(target=_do, daemon=True).start()

    def _scan_done(self, ports):
        self.scan_btn.config(state="normal")
        if ports:
            self.port_var.set(ports[0])
            self.status_lbl.config(
                text=f"Found: {', '.join(ports)}", foreground="blue")
        else:
            self.status_lbl.config(text="No COM ports found", foreground="red")

    def _connect(self):
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("No Port", "Enter a COM port first.")
            return
        self.status_lbl.config(text="Connecting…", foreground="orange")
        self.update()
        if self.on_connect(port, int(self.baud_var.get())):
            self.connect_btn.config(state="disabled")
            self.disconnect_btn.config(state="normal")
            self.port_entry.config(state="disabled")
            self.scan_btn.config(state="disabled")
            self.status_lbl.config(
                text=f"Connected ({port})", foreground="green")
        else:
            self.status_lbl.config(text="Connection failed", foreground="red")

    def _disconnect(self):
        self.on_disconnect()
        self.connect_btn.config(state="normal")
        self.disconnect_btn.config(state="disabled")
        self.port_entry.config(state="normal")
        self.scan_btn.config(state="normal")
        self.status_lbl.config(text="Disconnected", foreground="red")


# =============================================================================
# Control tab
# =============================================================================

class ControlPanel(ttk.LabelFrame):
    """
    Main valve control:
      Left  — command buttons and angle setpoint
      Right — live position display with butterfly visualization
      Bottom— scrolling position strip chart
    """

    def __init__(self, parent, controller_getter):
        super().__init__(parent, text="Valve Control", padding=10)
        self.get_controller = controller_getter
        self._history_t:   deque = deque(maxlen=HISTORY_LEN)
        self._history_pos: deque = deque(maxlen=HISTORY_LEN)
        self._t0           = time.monotonic()
        self._auto_refresh = False
        self._refresh_job  = None
        self._ramp_stop:   Optional[threading.Event] = None
        self._ramp_thread: Optional[threading.Thread] = None
        self._build()

    # =========================================================================
    # Build
    # =========================================================================

    def _build(self):
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)

        # ---- Left: control buttons ----
        ctrl = ttk.LabelFrame(top, text="Controls", padding=8)
        ctrl.grid(row=0, column=0, sticky="nsw", padx=(0, 14))

        # Open / Close / Stop
        btn_row = ttk.Frame(ctrl)
        btn_row.grid(row=0, column=0, columnspan=2, pady=(0, 6))

        self.open_btn  = ttk.Button(btn_row, text="OPEN",
                                     command=self._cmd_open,  width=8)
        self.open_btn.pack(side="left", padx=4)
        self.close_btn = ttk.Button(btn_row, text="CLOSE",
                                     command=self._cmd_close, width=8)
        self.close_btn.pack(side="left", padx=4)
        self.stop_btn  = ttk.Button(btn_row, text="STOP",
                                     command=self._cmd_stop,  width=8)
        self.stop_btn.pack(side="left", padx=4)

        # Angle setpoint
        ang_frm = ttk.LabelFrame(ctrl, text="Angle Setpoint", padding=6)
        ang_frm.grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)

        self.angle_slider_var = tk.DoubleVar(value=0.0)
        ttk.Scale(ang_frm, from_=0, to=90,
                  variable=self.angle_slider_var,
                  orient="horizontal", length=200,
                  command=self._on_slider).grid(
            row=0, column=0, columnspan=3, padx=4, pady=(4, 0))

        ang_entry_row = ttk.Frame(ang_frm)
        ang_entry_row.grid(row=1, column=0, columnspan=3, pady=4)
        self.angle_entry_var = tk.StringVar(value="0.0")
        ttk.Entry(ang_entry_row, textvariable=self.angle_entry_var,
                  width=8).pack(side="left", padx=4)
        ttk.Label(ang_entry_row, text="°").pack(side="left")
        ttk.Button(ang_entry_row, text="Go",
                   command=self._cmd_set_angle, width=6).pack(
            side="left", padx=6)

        # Step ±1°
        step_row = ttk.Frame(ctrl)
        step_row.grid(row=2, column=0, columnspan=2, pady=4)
        ttk.Label(step_row, text="Step:").pack(side="left", padx=(0, 4))
        ttk.Button(step_row, text="−1°",
                   command=self._cmd_step_close, width=5).pack(side="left", padx=3)
        ttk.Button(step_row, text="+1°",
                   command=self._cmd_step_open,  width=5).pack(side="left", padx=3)

        # Ramp to angle
        ramp_frm = ttk.LabelFrame(ctrl, text="Ramp to Angle", padding=6)
        ramp_frm.grid(row=3, column=0, columnspan=2, sticky="ew", pady=6)

        ramp_top = ttk.Frame(ramp_frm)
        ramp_top.pack(fill="x")
        ttk.Label(ramp_top, text="Target:").pack(side="left", padx=(0, 2))
        self.ramp_target_var = tk.StringVar(value="0.0")
        ttk.Entry(ramp_top, textvariable=self.ramp_target_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(ramp_top, text="°  Rate:").pack(side="left", padx=(4, 2))
        self.ramp_rate_var = tk.StringVar(value="1.0")
        ttk.Entry(ramp_top, textvariable=self.ramp_rate_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(ramp_top, text="°/s").pack(side="left")

        ramp_bot = ttk.Frame(ramp_frm)
        ramp_bot.pack(fill="x", pady=(4, 0))
        self.ramp_start_btn = ttk.Button(ramp_bot, text="Start Ramp",
                                          command=self._cmd_start_ramp, width=11)
        self.ramp_start_btn.pack(side="left", padx=(0, 4))
        self.ramp_cancel_btn = ttk.Button(ramp_bot, text="Cancel",
                                           command=self._cmd_cancel_ramp,
                                           width=8, state="disabled")
        self.ramp_cancel_btn.pack(side="left", padx=4)
        self.ramp_status_var = tk.StringVar(value="")
        ttk.Label(ramp_bot, textvariable=self.ramp_status_var,
                  foreground="blue", width=14).pack(side="left", padx=6)

        # Home / Reset
        home_row = ttk.Frame(ctrl)
        home_row.grid(row=4, column=0, columnspan=2, pady=6)
        ttk.Button(home_row, text="Home",
                   command=self._cmd_home,  width=10).pack(side="left", padx=4)
        ttk.Button(home_row, text="Reset",
                   command=self._cmd_reset, width=10).pack(side="left", padx=4)

        # ---- Right: position display ----
        disp = ttk.LabelFrame(top, text="Position", padding=8)
        disp.grid(row=0, column=1, sticky="nsew")

        # Large numeric readout
        self.pos_var = tk.StringVar(value="---")
        self.pos_lbl = ttk.Label(
            disp, textvariable=self.pos_var,
            font=("Courier", 24, "bold"), foreground="gray",
            width=7, anchor="center")
        self.pos_lbl.grid(row=0, column=0, padx=10, pady=6)

        # Butterfly cross-section canvas
        self.valve_canvas = tk.Canvas(
            disp, width=90, height=90,
            bg="#f4f4f4", highlightthickness=1,
            highlightbackground="#bbbbbb")
        self.valve_canvas.grid(row=1, column=0, padx=10, pady=4)
        self._draw_butterfly(None)

        # Auto-refresh controls
        rf = ttk.Frame(disp)
        rf.grid(row=2, column=0, pady=4)
        ttk.Button(rf, text="Read", command=self._read_once).pack(
            side="left", padx=3)
        self.auto_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(rf, text="Auto", variable=self.auto_var,
                         command=self._toggle_auto).pack(side="left", padx=3)
        self.interval_var = tk.StringVar(value="1")
        ttk.Spinbox(rf, textvariable=self.interval_var,
                    from_=1, to=60, width=4).pack(side="left", padx=2)
        ttk.Label(rf, text="s").pack(side="left")

        ttk.Button(disp, text="Clear History",
                   command=self._clear_history).grid(
            row=3, column=0, pady=4)

        # ---- Bottom: strip chart ----
        self.fig, self.ax = plt.subplots(figsize=(7.5, 2.4), dpi=90)
        self.fig.patch.set_facecolor("#f0f0f0")
        self.ax.set_facecolor("#f8f8f8")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Position (°)")
        self.ax.set_ylim(-2, 92)
        self.ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
        self.ax.axhline(0,  color="red",   linestyle="--", alpha=0.3, lw=1)
        self.ax.axhline(90, color="green", linestyle="--", alpha=0.3, lw=1)
        self.ax.grid(True, linestyle="--", alpha=0.4)
        self._line, = self.ax.plot([], [], "b-o", ms=3, label="Angle")
        self.ax.legend(loc="upper left", fontsize=8)
        self.fig.tight_layout()

        canvas = FigureCanvasTkAgg(self.fig, master=self)
        canvas.get_tk_widget().grid(
            row=1, column=0, sticky="nsew", padx=5, pady=5)
        self._mpl_canvas = canvas
        self.rowconfigure(1, weight=1)

    # =========================================================================
    # Butterfly visualization
    # =========================================================================

    def _draw_butterfly(self, angle_deg: Optional[float]):
        """
        Draw a valve cross-section: a circle (bore) with a line (butterfly).
        0° = vertical line (closed), 90° = horizontal line (open).
        """
        self.valve_canvas.delete("all")
        cx, cy, r = 45, 45, 32

        # Bore circle
        self.valve_canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline="#555555", width=2)

        if angle_deg is None:
            # Dashed line — position unknown
            self.valve_canvas.create_line(
                cx - r, cy, cx + r, cy,
                fill="#aaaaaa", width=3, dash=(4, 3))
            self.valve_canvas.create_text(
                cx, cy + r + 10, text="---",
                font=("Courier", 9), fill="#888888")
            return

        # Butterfly line rotates from vertical (0°) to horizontal (90°)
        rad = math.radians(90.0 - angle_deg)
        x1 = cx + r * math.cos(rad)
        y1 = cy - r * math.sin(rad)
        x2 = cx - r * math.cos(rad)
        y2 = cy + r * math.sin(rad)

        color = _position_color(angle_deg)
        self.valve_canvas.create_line(
            x1, y1, x2, y2, fill=color, width=5, capstyle=tk.ROUND)

        self.valve_canvas.create_text(
            cx, cy + r + 10,
            text=f"{angle_deg:.1f}°",
            font=("Courier", 9, "bold"), fill="#333333")

    # =========================================================================
    # Position reading / auto-refresh
    # =========================================================================

    def _read_once(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        threading.Thread(target=self._do_read, daemon=True).start()

    def _do_read(self):
        ctl = self.get_controller()
        if not ctl:
            return
        try:
            pos = ctl.get_position()
            self.after(0, lambda: self._update_display(pos))
        except Exception as e:
            self.after(0, lambda: self._show_read_error(str(e)))

    def _update_display(self, pos: Optional[float]):
        if pos is not None:
            self.pos_var.set(f"{pos:.1f}°")
            self.pos_lbl.config(foreground=_position_color(pos))
        else:
            self.pos_var.set("ERROR")
            self.pos_lbl.config(foreground="red")
        self._draw_butterfly(pos)

        t = time.monotonic() - self._t0
        self._history_t.append(t)
        self._history_pos.append(pos)
        self._redraw_chart()

    def _show_read_error(self, _msg: str):
        self.pos_var.set("ERROR")
        self.pos_lbl.config(foreground="red")
        self._draw_butterfly(None)

    def _redraw_chart(self):
        t_arr   = np.array(self._history_t, dtype=float)
        pos_arr = np.array(
            [v if v is not None else np.nan for v in self._history_pos],
            dtype=float)
        self._line.set_data(t_arr, pos_arr)
        if len(t_arr) > 1:
            self.ax.set_xlim(t_arr[0], max(t_arr[-1], t_arr[0] + 10))
        self._mpl_canvas.draw_idle()

    def _clear_history(self):
        self._history_t.clear()
        self._history_pos.clear()
        self._t0 = time.monotonic()
        self._line.set_data([], [])
        self._mpl_canvas.draw_idle()

    def _toggle_auto(self):
        if self.auto_var.get():
            self._auto_refresh = True
            self._schedule_next()
        else:
            self._auto_refresh = False
            if self._refresh_job:
                self.after_cancel(self._refresh_job)
                self._refresh_job = None

    def _schedule_next(self):
        if not self._auto_refresh:
            return
        try:
            ms = int(float(self.interval_var.get()) * 1000)
        except ValueError:
            ms = 1000
        self._refresh_job = self.after(ms, self._auto_tick)

    def _auto_tick(self):
        ctl = self.get_controller()
        if ctl and ctl.is_connected:
            threading.Thread(target=self._do_read, daemon=True).start()
        self._schedule_next()

    def stop_auto(self):
        """Stop auto-refresh and any active ramp (called on disconnect / close)."""
        self._auto_refresh = False
        self.auto_var.set(False)
        if self._refresh_job:
            self.after_cancel(self._refresh_job)
            self._refresh_job = None
        self._cmd_cancel_ramp()

    # =========================================================================
    # Valve command helpers
    # =========================================================================

    def _require_connected(self) -> Optional[CommandValveController]:
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return None
        return ctl

    def _bg(self, func, *args):
        """Run func(*args) in a daemon thread."""
        threading.Thread(target=func, args=args, daemon=True).start()

    def _cmd_open(self):
        ctl = self._require_connected()
        if ctl:
            self._bg(ctl.open)

    def _cmd_close(self):
        ctl = self._require_connected()
        if ctl:
            self._bg(ctl.close)

    def _cmd_stop(self):
        ctl = self._require_connected()
        if ctl:
            self._bg(ctl.stop)

    def _cmd_step_open(self):
        ctl = self._require_connected()
        if ctl:
            self._bg(ctl.step_open)

    def _cmd_step_close(self):
        ctl = self._require_connected()
        if ctl:
            self._bg(ctl.step_close)

    def _on_slider(self, _=None):
        self.angle_entry_var.set(f"{self.angle_slider_var.get():.1f}")

    def _cmd_set_angle(self):
        ctl = self._require_connected()
        if not ctl:
            return
        try:
            angle = float(self.angle_entry_var.get())
        except ValueError:
            messagebox.showwarning("Invalid Angle",
                                   "Enter a number between 0.0 and 90.0.")
            return
        if not 0.0 <= angle <= 90.0:
            messagebox.showwarning("Invalid Angle",
                                   "Angle must be between 0.0 and 90.0°.")
            return
        self.angle_slider_var.set(angle)
        self._bg(ctl.set_angle, angle)

    def _cmd_start_ramp(self):
        ctl = self._require_connected()
        if not ctl:
            return
        try:
            target = float(self.ramp_target_var.get())
            rate   = float(self.ramp_rate_var.get())
        except ValueError:
            messagebox.showwarning("Invalid Input",
                                   "Target and rate must be numbers.")
            return
        if not 0.0 <= target <= 90.0:
            messagebox.showwarning("Invalid Target",
                                   "Target angle must be 0.0–90.0°.")
            return
        if rate <= 0:
            messagebox.showwarning("Invalid Rate",
                                   "Rate must be greater than 0 °/s.")
            return

        # Cancel any existing ramp first
        self._cmd_cancel_ramp()

        self._ramp_stop = threading.Event()
        stop = self._ramp_stop   # local ref for the thread closure

        self.ramp_start_btn.config(state="disabled")
        self.ramp_cancel_btn.config(state="normal")
        self.ramp_status_var.set(f"→ {target:.1f}°")

        def _on_update(cmd_deg: float):
            self.after(0, lambda: self.ramp_status_var.set(
                f"cmd: {cmd_deg:.1f}°"))

        def _run():
            reached = ctl.ramp_to_angle(
                target, rate, stop, on_update=_on_update)
            def _done():
                self.ramp_start_btn.config(state="normal")
                self.ramp_cancel_btn.config(state="disabled")
                self.ramp_status_var.set(
                    "Done" if reached else "Cancelled")
            self.after(0, _done)

        self._ramp_thread = threading.Thread(target=_run, daemon=True)
        self._ramp_thread.start()

    def _cmd_cancel_ramp(self):
        if self._ramp_stop is not None:
            self._ramp_stop.set()
            self._ramp_stop = None
        # Button state is reset by the thread's _done callback;
        # force-reset here in case called before thread starts
        self.ramp_start_btn.config(state="normal")
        self.ramp_cancel_btn.config(state="disabled")

    def _cmd_home(self):
        ctl = self._require_connected()
        if not ctl:
            return
        if messagebox.askyesno("Home Valve",
                                "Run homing cycle?\n"
                                "This takes 10–30 seconds and commands\n"
                                "are inactive while homing."):
            self._bg(ctl.home)

    def _cmd_reset(self):
        ctl = self._require_connected()
        if not ctl:
            return
        if messagebox.askyesno("Reset Valve",
                                "Reboot and re-home the valve?\n"
                                "This takes 10–30 seconds."):
            self._bg(ctl.reset)


# =============================================================================
# Status & Config tab
# =============================================================================

class StatusPanel(ttk.Frame):
    """
    Diagnostics panel: temperature, error/warning codes, firmware info,
    slow mode toggle, after-home angle, and a raw command entry.
    """

    def __init__(self, parent, controller_getter):
        super().__init__(parent, padding=10)
        self.get_controller = controller_getter
        self._build()

    def _build(self):
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        # ---- Status readout ----
        status_frm = ttk.LabelFrame(left, text="Live Status", padding=8)
        status_frm.pack(fill="x", pady=(0, 10))

        self._status_fields: dict[str, tk.StringVar] = {}
        for row_idx, (label, key) in enumerate([
            ("Temperature", "temp"),
            ("Error Code",  "error"),
            ("Warning Code","warning"),
        ]):
            ttk.Label(status_frm, text=f"{label}:",
                      font=("TkDefaultFont", 10, "bold")).grid(
                row=row_idx, column=0, sticky="e", padx=8, pady=4)
            var = tk.StringVar(value="---")
            self._status_fields[key] = var
            ttk.Label(status_frm, textvariable=var,
                      font=("Courier", 11), width=40,
                      anchor="w").grid(
                row=row_idx, column=1, sticky="w", padx=8, pady=4)

        ttk.Button(status_frm, text="Refresh Status",
                   command=self._refresh_status).grid(
            row=3, column=0, columnspan=2, pady=6)

        # ---- Identification ----
        info_frm = ttk.LabelFrame(left, text="Identification", padding=8)
        info_frm.pack(fill="x", pady=(0, 10))

        self._info_fields: dict[str, tk.StringVar] = {}
        for row_idx, (label, key) in enumerate([
            ("Firmware",  "firmware"),
            ("Part #",    "pn"),
            ("Serial #",  "sn"),
        ]):
            ttk.Label(info_frm, text=f"{label}:",
                      font=("TkDefaultFont", 10, "bold")).grid(
                row=row_idx, column=0, sticky="e", padx=8, pady=4)
            var = tk.StringVar(value="---")
            self._info_fields[key] = var
            ttk.Label(info_frm, textvariable=var,
                      font=("Courier", 11), width=24,
                      anchor="w").grid(
                row=row_idx, column=1, sticky="w", padx=8, pady=4)

        ttk.Button(info_frm, text="Read Info",
                   command=self._read_info).grid(
            row=3, column=0, columnspan=2, pady=6)

        # ---- Configuration ----
        cfg_frm = ttk.LabelFrame(right, text="Configuration", padding=8)
        cfg_frm.pack(fill="x", pady=(0, 10))

        # Slow mode
        ttk.Label(cfg_frm, text="Slow Mode:",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=0, column=0, sticky="e", padx=8, pady=6)
        slow_row = ttk.Frame(cfg_frm)
        slow_row.grid(row=0, column=1, sticky="w", padx=8, pady=6)
        self.slow_on_btn  = ttk.Button(slow_row, text="On",
                                        command=lambda: self._set_slow(True),
                                        width=6)
        self.slow_on_btn.pack(side="left", padx=3)
        self.slow_off_btn = ttk.Button(slow_row, text="Off",
                                        command=lambda: self._set_slow(False),
                                        width=6)
        self.slow_off_btn.pack(side="left", padx=3)

        # After-home angle
        ttk.Label(cfg_frm, text="After-Home °:",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=1, column=0, sticky="e", padx=8, pady=6)
        ah_row = ttk.Frame(cfg_frm)
        ah_row.grid(row=1, column=1, sticky="w", padx=8, pady=6)
        self.after_home_var = tk.StringVar(value="0")
        ttk.Spinbox(ah_row, textvariable=self.after_home_var,
                    from_=0, to=90, width=6).pack(side="left", padx=3)
        ttk.Button(ah_row, text="Set",
                   command=self._set_after_home,
                   width=5).pack(side="left", padx=3)
        ttk.Button(ah_row, text="Read",
                   command=self._read_after_home,
                   width=5).pack(side="left", padx=3)

        # ---- Raw command ----
        raw_frm = ttk.LabelFrame(right, text="Raw Serial Command", padding=8)
        raw_frm.pack(fill="x", pady=(0, 10))

        ttk.Label(raw_frm, text="Command:").grid(
            row=0, column=0, sticky="e", padx=6, pady=4)
        self.raw_cmd_var = tk.StringVar()
        raw_entry = ttk.Entry(raw_frm, textvariable=self.raw_cmd_var, width=24)
        raw_entry.grid(row=0, column=1, sticky="w", padx=4, pady=4)
        raw_entry.bind("<Return>", lambda _e: self._send_raw())
        ttk.Button(raw_frm, text="Send",
                   command=self._send_raw, width=7).grid(
            row=0, column=2, padx=6, pady=4)

        ttk.Label(raw_frm, text="Reply:").grid(
            row=1, column=0, sticky="e", padx=6, pady=4)
        self.raw_reply_var = tk.StringVar(value="")
        ttk.Label(raw_frm, textvariable=self.raw_reply_var,
                  font=("Courier", 11), foreground="blue",
                  width=26, anchor="w").grid(
            row=1, column=1, columnspan=2, sticky="w", padx=4, pady=4)

    # =========================================================================
    # Status / info refresh
    # =========================================================================

    def _refresh_status(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        threading.Thread(target=self._do_status_read, daemon=True).start()

    def _do_status_read(self):
        ctl = self.get_controller()
        if not ctl:
            return
        try:
            status = ctl.read_status()
            self.after(0, lambda: self._update_status(status))
        except Exception as e:
            self.after(0, lambda: self._status_error(str(e)))

    def _update_status(self, status):
        temp = status.temp_c
        self._status_fields["temp"].set(
            f"{temp:.1f} °C" if temp is not None else "---")

        err = status.error_code
        if err is not None:
            self._status_fields["error"].set(
                f"{err} — {error_description(err)}")
        else:
            self._status_fields["error"].set("---")

        warn = status.warning_code
        if warn is not None:
            from cv_valve import warning_description as wd
            self._status_fields["warning"].set(
                f"{warn} — {wd(warn)}")
        else:
            self._status_fields["warning"].set("---")

    def _status_error(self, _msg: str):
        for v in self._status_fields.values():
            v.set("READ ERROR")

    def _read_info(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        threading.Thread(target=self._do_info_read, daemon=True).start()

    def _do_info_read(self):
        ctl = self.get_controller()
        if not ctl:
            return
        try:
            info = ctl.read_info()
            self.after(0, lambda: self._update_info(info))
        except Exception:
            pass

    def _update_info(self, info):
        self._info_fields["firmware"].set(info.firmware_version or "---")
        self._info_fields["pn"].set(info.part_number      or "---")
        self._info_fields["sn"].set(info.serial_number    or "---")

    # =========================================================================
    # Configuration commands
    # =========================================================================

    def _set_slow(self, enabled: bool):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        threading.Thread(
            target=lambda: ctl.set_slow_mode(enabled), daemon=True).start()

    def _set_after_home(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        try:
            angle = int(self.after_home_var.get())
        except ValueError:
            messagebox.showwarning("Invalid Angle",
                                   "After-home angle must be an integer 0–90.")
            return
        threading.Thread(
            target=lambda: ctl.set_after_home_angle(angle), daemon=True).start()

    def _read_after_home(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return

        def _do():
            val = ctl.get_after_home_angle()
            if val is not None:
                self.after(0, lambda: self.after_home_var.set(str(int(val))))

        threading.Thread(target=_do, daemon=True).start()

    # =========================================================================
    # Raw command
    # =========================================================================

    def _send_raw(self):
        ctl = self.get_controller()
        if not ctl or not ctl.is_connected:
            messagebox.showwarning("Not Connected", "Connect to the valve first.")
            return
        cmd = self.raw_cmd_var.get().strip()
        if not cmd:
            return

        def _do():
            try:
                reply = ctl.send_raw(cmd)
                self.after(0, lambda: self.raw_reply_var.set(reply))
            except Exception as e:
                self.after(0, lambda: self.raw_reply_var.set(f"ERROR: {e}"))

        threading.Thread(target=_do, daemon=True).start()


# =============================================================================
# Main application
# =============================================================================

class CommandValveApp(tk.Tk):
    """Main application window for the CommandValve controller."""

    def __init__(self):
        super().__init__()
        self.title("Ideal Vacuum CommandValve Controller")
        self.minsize(860, 680)
        self.controller: Optional[CommandValveController] = None
        self._build()

    def _build(self):
        # Connection bar
        self.conn_frame = ConnectionFrame(
            self, self._on_connect, self._on_disconnect)
        self.conn_frame.pack(fill="x", padx=10, pady=6)

        # Notebook
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=4)

        self.control_panel = ControlPanel(nb, self._get_controller)
        nb.add(self.control_panel, text="  Valve Control  ")

        self.status_panel = StatusPanel(nb, self._get_controller)
        nb.add(self.status_panel, text="  Status & Config  ")

        # Status bar
        self.status_var = tk.StringVar(value="Ready — not connected")
        ttk.Label(self, textvariable=self.status_var,
                  relief="sunken", anchor="w").pack(
            fill="x", side="bottom", padx=2, pady=2)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # =========================================================================
    # Controller access
    # =========================================================================

    def _get_controller(self) -> Optional[CommandValveController]:
        return self.controller

    # =========================================================================
    # Connection callbacks
    # =========================================================================

    def _on_connect(self, port: str, baudrate: int) -> bool:
        self.controller = CommandValveController(port, baudrate)
        if self.controller.connect():
            self.status_var.set(f"Connected to CommandValve on {port}")
            return True
        self.controller = None
        self.status_var.set("Connection failed — check COM port and valve power")
        return False

    def _on_disconnect(self):
        self.control_panel.stop_auto()
        if self.controller:
            self.controller.disconnect()
            self.controller = None
        self.status_var.set("Disconnected")

    # =========================================================================
    # Close
    # =========================================================================

    def _on_close(self):
        self.control_panel.stop_auto()
        if self.controller and self.controller.is_connected:
            self.controller.disconnect()
        plt.close("all")
        self.destroy()


# =============================================================================
# Entry point
# =============================================================================

def main():
    app = CommandValveApp()
    app.mainloop()


if __name__ == "__main__":
    main()
