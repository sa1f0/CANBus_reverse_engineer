"""Decode timestamped capture snapshots and render a Rich live dashboard."""

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import pstdev

from cantools.database import DecodeError
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from can_re_agent.compiler.dbc_builder import flagged_reasons, load_dbc
from can_re_agent.hygiene.baseline import MessageKey
from can_re_agent.ingestion.can_listener import CaptureSnapshot
from can_re_agent.sensors.ground_truth import IMUSample, SpeedSample


@dataclass(frozen=True, slots=True)
class TelemetryUpdate:
    capture: CaptureSnapshot
    speed: SpeedSample | None = None
    imu: tuple[IMUSample, ...] = ()


class TelemetryDashboard:
    def __init__(self, dbc_path: str | Path, *, gear_labels: Mapping[int, str] | None = None):
        database = load_dbc(dbc_path)
        flags = flagged_reasons(database)
        signal_count = sum(len(message.signals) for message in database.messages)
        self.confidence = (f"{signal_count} verified  |  {len(flags)} flagged" if flags is not None
                           else f"{signal_count} defined signals  |  Confidence unavailable")
        self._messages = {
            MessageKey(message.frame_id, message.is_extended_frame, message.length, message.is_fd): message
            for message in database.messages
        }
        self._gear_labels = gear_labels or {}
        self._seen_frames = 0
        self.decoded_frames = 0
        self._values: dict = {}
        self._timestamps: dict[str, float] = {}
        self._lock = "--"
        self._imu_window: deque[IMUSample] = deque()

    def ingest(self, update: TelemetryUpdate) -> None:
        capture = update.capture
        pending = capture.received_count - self._seen_frames
        if pending < 0:
            raise ValueError("telemetry requires successive snapshots from one listener")
        if pending:
            for frame in capture.frames[-pending:]:
                if frame.is_error_frame or frame.is_remote_frame or frame.dlc != len(frame.data):
                    continue
                key = MessageKey(frame.arbitration_id, frame.is_extended_id, frame.dlc, frame.is_fd)
                message = self._messages.get(key)
                if message is None:
                    continue
                try:
                    decoded = message.decode(frame.data, decode_choices=False)
                except DecodeError:
                    continue
                self.decoded_frames += 1
                for name, value in decoded.items():
                    if frame.timestamp < self._timestamps.get(name, float("-inf")):
                        continue
                    self._timestamps[name] = frame.timestamp
                    self._values[name] = value
                    if name in ("lock", "unlock") and value == 1:
                        opposite = "unlock" if name == "lock" else "lock"
                        if frame.timestamp >= self._timestamps.get(opposite + "_event", float("-inf")):
                            self._lock = "Lock" if name == "lock" else "Unlock"
                            self._timestamps[name + "_event"] = frame.timestamp
            self._seen_frames = capture.received_count
        if not update.imu:
            self._imu_window.clear()
        for sample in update.imu:
            if self._imu_window and sample.timestamp <= self._imu_window[-1].timestamp:
                continue
            self._imu_window.append(sample)
            while self._imu_window[0].timestamp < sample.timestamp - 1:
                self._imu_window.popleft()

    def render(self, speed: SpeedSample | None) -> Panel:
        values = self._values
        velocity = values.get("speed")
        gear = values.get("gear_selector")
        if gear is not None:
            gear = self._gear_labels.get(gear, str(gear))
        imu = self._imu_window[-1] if self._imu_window else None
        vibration = (pstdev(s.longitudinal_accel_mps2 for s in self._imu_window)
                     if len(self._imu_window) >= 4 else None)

        table = Table.grid(padding=(0, 2), expand=True)
        table.add_column(ratio=1)
        table.add_column(ratio=1)
        table.add_row(Text("Decoded CAN telemetry", style="bold cyan"), Text("Ground truth", style="bold green"))
        table.add_row("Velocity  " + self._velocity(velocity),
                      "Speed reference  " + self._number(speed.speed_mps if speed else None, "m/s"))
        table.add_row("Engine RPM  " + self._number(values.get("neutral_rpm"), "rpm", 0),
                      "Longitudinal accel  " + self._number(imu.longitudinal_accel_mps2 if imu else None, "m/s^2"))
        table.add_row(Text(f"Gear  {gear if gear is not None else '--'}"),
                      "Yaw rate  " + self._number(imu.yaw_rate_deg_s if imu else None, "deg/s"))
        table.add_row("Door  " + self._switch("door_open", "Closed", "Open"),
                      "Vibration proxy (1 s RMS)  " + self._number(vibration, "m/s^2"))
        table.add_row(f"Last lock event  {self._lock}", "")
        table.add_row("Blinkers  L " + self._switch("left_blinker") + "  R " + self._switch("right_blinker"), "")
        table.add_row("Brake  " + self._switch("brake_switch", "Released", "Pressed"), "")
        table.add_row("Steering angle  " + self._number(values.get("steering"), "deg"), "")
        summary = Text(f"\n{self.confidence}  |  {self.decoded_frames} decoded frames", style="dim")
        return Panel(Group(table, summary), title="CAN live verifier", border_style="cyan")

    @staticmethod
    def _number(value, unit: str, decimals: int = 2) -> str:
        return f"{value:.{decimals}f} {unit}" if isinstance(value, (int, float)) else "--"

    @staticmethod
    def _velocity(value) -> str:
        return f"{value:.2f} m/s  |  {value * 3.6:.1f} km/h" if isinstance(value, (int, float)) else "--"

    def _switch(self, signal: str, off: str = "Off", on: str = "On") -> str:
        value = self._values.get(signal)
        return {0: off, 1: on}.get(value, "--")


def run_dashboard(dashboard: TelemetryDashboard, updates: Iterable[TelemetryUpdate], *,
                  console: Console | None = None) -> None:
    """Refresh on each capture update and keep the final view on exit."""
    with Live(dashboard.render(None), console=console, auto_refresh=False) as live:
        for update in updates:
            dashboard.ingest(update)
            live.update(dashboard.render(update.speed), refresh=True)
