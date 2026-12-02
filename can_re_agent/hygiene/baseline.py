"""Profile a caller-selected idle window without using mock signal definitions.

Mask bits are 1 only for observed rolling counters and verified trailing
sum-modulo-256 checksums. Static bits remain available for later action tests.
Analog noise is measured in raw counts. Adjacent 16-bit analog fields are
candidate interpretations, since an idle capture cannot establish boundaries.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from statistics import mean, median, pstdev

import can

from can_re_agent.config import (
    BASELINE_JITTER_MAX_RANGE,
    BASELINE_JITTER_MIN_UNIQUE,
    BASELINE_MIN_SAMPLES,
    BASELINE_STATIC_MIN_SAMPLES,
)
from can_re_agent.ingestion.can_listener import CanFrame


class Classification(str, Enum):
    STATIC = "STATIC"
    ROLLING_COUNTER = "ROLLING_COUNTER"
    CHECKSUM = "CHECKSUM"
    ANALOG_JITTER = "ANALOG_JITTER"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class MessageKey:
    arbitration_id: int
    is_extended_id: bool
    dlc: int
    is_fd: bool


@dataclass(frozen=True, slots=True)
class NoiseFloor:
    """Population standard deviation and observed range in raw counts."""

    minimum: int
    maximum: int
    mean: float
    stddev: float

    @property
    def peak_to_peak(self) -> int:
        return self.maximum - self.minimum


@dataclass(frozen=True, slots=True)
class FieldProfile:
    start_bit: int
    bit_length: int
    classification: Classification
    byte_order: str = "little"
    noise_floor: NoiseFloor | None = None


@dataclass(frozen=True, slots=True)
class ByteProfile:
    index: int
    classification: Classification
    static_mask: int
    exclusion_mask: int
    noise_floor: NoiseFloor


@dataclass(frozen=True, slots=True)
class MessageBaseline:
    sample_count: int
    classification: Classification
    bytes: tuple[ByteProfile, ...]
    fields: tuple[FieldProfile, ...]
    median_period_s: float | None
    period_stddev_s: float | None

    @property
    def exclusion_mask(self) -> bytes:
        return bytes(byte.exclusion_mask for byte in self.bytes)


def _noise(values: list[int]) -> NoiseFloor:
    return NoiseFloor(min(values), max(values), mean(values), pstdev(values))


def _is_analog_jitter(values: list[int]) -> bool:
    differences = [b - a for a, b in zip(values, values[1:])]
    return (
        len(values) >= BASELINE_MIN_SAMPLES
        and len(set(values)) >= BASELINE_JITTER_MIN_UNIQUE
        and max(values) - min(values) <= BASELINE_JITTER_MAX_RANGE
        and any(delta > 0 for delta in differences)
        and any(delta < 0 for delta in differences)
    )


def _counter_fields(values: list[int], byte_index: int) -> list[FieldProfile]:
    """Require consecutive increments, a complete cycle, and a witnessed wrap."""
    fields = []
    for width, shift in ((8, 0), (4, 0), (4, 4)):
        modulus = 1 << width
        extracted = [(value >> shift) & (modulus - 1) for value in values]
        if (
            len(set(extracted)) == modulus
            and any(b < a for a, b in zip(extracted, extracted[1:]))
            and all((b - a) % modulus == 1 for a, b in zip(extracted, extracted[1:]))
        ):
            fields.append(FieldProfile(byte_index * 8 + shift, width, Classification.ROLLING_COUNTER))
            if width == 8:
                break
    return fields


def _profile_message(frames: list[CanFrame | can.Message]) -> MessageBaseline:
    payloads = [bytes(frame.data) for frame in frames]
    columns = [list(column) for column in zip(*payloads)]
    fields = []
    byte_profiles = []
    enough_samples = len(frames) >= BASELINE_MIN_SAMPLES
    enough_static_samples = len(frames) >= BASELINE_STATIC_MIN_SAMPLES

    for index, values in enumerate(columns):
        noise = _noise(values)
        varying_bits = 0
        for value in values:
            varying_bits |= value ^ values[0]
        static_mask = (~varying_bits & 0xFF) if enough_static_samples else 0
        exclusion_mask = 0
        classification = Classification.UNKNOWN
        checksum = (
            enough_samples
            and index == len(columns) - 1
            and len(columns) > 1
            and len(set(values)) >= BASELINE_JITTER_MIN_UNIQUE
            and all(payload[-1] == sum(payload[:-1]) % 256 for payload in payloads)
        )
        if enough_static_samples and noise.peak_to_peak == 0:
            classification = Classification.STATIC
        elif checksum:
            classification = Classification.CHECKSUM
            exclusion_mask = 0xFF
            fields.append(FieldProfile(index * 8, 8, classification))
        elif enough_samples:
            counters = _counter_fields(values, index)
            if counters:
                classification = Classification.ROLLING_COUNTER
                fields.extend(counters)
                for counter in counters:
                    exclusion_mask |= ((1 << counter.bit_length) - 1) << (counter.start_bit % 8)
            elif _is_analog_jitter(values):
                classification = Classification.ANALOG_JITTER
                fields.append(FieldProfile(index * 8, 8, classification, noise_floor=noise))
        byte_profiles.append(ByteProfile(index, classification, static_mask, exclusion_mask, noise))

    # Retain plausible two-byte interpretations, including a static high byte.
    for index in range(len(columns) - 1):
        pair = byte_profiles[index:index + 2]
        if any(byte.exclusion_mask for byte in pair):
            continue
        for byte_order in ("little", "big"):
            values = [int.from_bytes(payload[index:index + 2], byte_order) for payload in payloads]
            if _is_analog_jitter(values):
                fields.append(FieldProfile(
                    index * 8, 16, Classification.ANALOG_JITTER, byte_order, _noise(values)
                ))

    classification = Classification.UNKNOWN
    if enough_static_samples and all(payload == payloads[0] for payload in payloads):
        classification = Classification.STATIC
    periods = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:])]
    return MessageBaseline(
        sample_count=len(frames),
        classification=classification,
        bytes=tuple(byte_profiles),
        fields=tuple(fields),
        median_period_s=median(periods) if periods else None,
        period_stddev_s=pstdev(periods) if periods else None,
    )


def profile_idle(frames: Iterable[CanFrame | can.Message]) -> dict[MessageKey, MessageBaseline]:
    """Profile an idle slice, grouping by CAN ID, ID format, DLC, and FD flag.

    Remote and error frames are skipped. Invalid payload lengths and timestamps
    raise ValueError. Frames are sorted by timestamp within each message type.
    Static classification requires two observations. Dynamic classifications
    require BASELINE_MIN_SAMPLES. All classifications describe this window only.
    Counter detection requires a complete cycle with an observed wrap. Checksum
    detection currently supports a trailing sum of preceding bytes modulo 256.
    """
    groups = defaultdict(list)
    for frame in frames:
        if frame.is_remote_frame or frame.is_error_frame:
            continue
        if not math.isfinite(frame.timestamp) or frame.timestamp < 0:
            raise ValueError("frame timestamps must be finite and nonnegative")
        if frame.dlc != len(frame.data) or not 0 <= frame.dlc <= (64 if frame.is_fd else 8):
            raise ValueError("frame DLC must match a valid payload length")
        key = MessageKey(frame.arbitration_id, frame.is_extended_id, frame.dlc, frame.is_fd)
        groups[key].append(frame)
    return {
        key: _profile_message(sorted(group, key=lambda frame: frame.timestamp))
        for key, group in groups.items()
    }
