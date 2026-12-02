"""Bounded, thread-safe capture of raw python-can messages."""

from collections import deque
from dataclasses import dataclass
from threading import Lock

import can

from can_re_agent.config import FRAME_BUFFER_CAPACITY


@dataclass(frozen=True, slots=True)
class CanFrame:
    """Immutable CAN frame with its original backend timestamp in seconds."""

    timestamp: float
    arbitration_id: int
    data: bytes
    dlc: int
    is_extended_id: bool
    is_remote_frame: bool
    is_error_frame: bool
    is_fd: bool


@dataclass(frozen=True, slots=True)
class CaptureSnapshot:
    """Frames in receive order and the lifetime count at the same instant."""

    frames: tuple[CanFrame, ...]
    received_count: int

    @property
    def evicted_count(self) -> int:
        """Number of frames overwritten in this ring buffer."""
        return self.received_count - len(self.frames)


class CanListener(can.Listener):
    """Collect frames from a python-can Notifier in a fixed-capacity ring."""

    def __init__(self, capacity: int = FRAME_BUFFER_CAPACITY) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._frames: deque[CanFrame] = deque(maxlen=capacity)
        self._received_count = 0
        self._lock = Lock()

    def on_message_received(self, msg: can.Message) -> None:
        frame = CanFrame(
            timestamp=msg.timestamp,
            arbitration_id=msg.arbitration_id,
            data=bytes(msg.data),
            dlc=msg.dlc,
            is_extended_id=msg.is_extended_id,
            is_remote_frame=msg.is_remote_frame,
            is_error_frame=msg.is_error_frame,
            is_fd=msg.is_fd,
        )
        with self._lock:
            self._frames.append(frame)
            self._received_count += 1

    def snapshot(self) -> CaptureSnapshot:
        with self._lock:
            return CaptureSnapshot(tuple(self._frames), self._received_count)

    def slice(self, t_start: float, t_end: float) -> tuple[CanFrame, ...]:
        """Return retained frames in receive order with timestamps in [t_start, t_end)."""
        if not (t_start <= t_end):
            raise ValueError("t_start must be less than or equal to t_end")
        frames = self.snapshot().frames
        return tuple(frame for frame in frames if t_start <= frame.timestamp < t_end)
