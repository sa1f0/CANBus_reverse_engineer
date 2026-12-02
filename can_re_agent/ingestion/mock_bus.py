"""Seeded offline CAN traffic and ground truth on a shared clock."""

import math
import random
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import IntEnum

import can

SAMPLE_RATE_HZ = 20
DEFAULT_SAMPLE_COUNT = 12 * SAMPLE_RATE_HZ
DEFAULT_START_TIMESTAMP = 1_700_000_000.0
TIMESTAMP_JITTER_S = 0.002
WHEELBASE_M = 2.7


class MockGear(IntEnum):
    PARK = 0
    REVERSE = 1
    NEUTRAL = 2
    DRIVE = 3


@dataclass(frozen=True, slots=True)
class MockGroundTruth:
    timestamp: float
    speed_mps: float
    longitudinal_accel_mps2: float
    yaw_rate_deg_s: float
    door_open: bool
    engine_rpm: float = 800.0
    steering_angle_deg: float = 0.0
    brake_pressed: bool = False
    gear: MockGear = MockGear.PARK
    door_lock_pulse: bool = False
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    door_unlock_pulse: bool = False
    throttle_pct: float | None = None


@dataclass(frozen=True, slots=True)
class MockSample:
    ground_truth: MockGroundTruth
    frames: tuple[can.Message, ...]


def _ground_truth(elapsed_s: float, timestamp: float, rpm_jitter: float) -> MockGroundTruth:
    if elapsed_s < 2.5:
        speed, accel = 0.0, 0.0
    elif elapsed_s < 5.5:
        speed, accel = 4.0 * (elapsed_s - 2.5), 4.0
    elif elapsed_s < 7.5:
        speed, accel = 12.0, 0.0
    elif elapsed_s < 9.5:
        speed, accel = 6.0 * (9.5 - elapsed_s), -6.0
    else:
        speed, accel = 0.0, 0.0

    if 2.25 <= elapsed_s < 9.75:
        gear = MockGear.DRIVE
    elif 9.75 <= elapsed_s < 10.65:
        gear = MockGear.NEUTRAL
    elif 10.65 <= elapsed_s < 11.65:
        gear = MockGear.REVERSE
    else:
        gear = MockGear.PARK

    steering = 8.0 * math.sin(2.0 * (elapsed_s - 2.5)) if speed > 0 else 0.0
    yaw_rate = math.degrees(speed * math.tan(math.radians(steering)) / WHEELBASE_M)
    blink_on = elapsed_s % 1.0 < 0.5
    return MockGroundTruth(
        timestamp=timestamp,
        speed_mps=speed,
        longitudinal_accel_mps2=accel,
        yaw_rate_deg_s=yaw_rate,
        door_open=1.0 <= elapsed_s < 1.3 or 1.7 <= elapsed_s < 2.0,
        engine_rpm=800.0 + 150.0 * speed + rpm_jitter,
        steering_angle_deg=steering,
        brake_pressed=1.7 <= elapsed_s < 2.5 or 7.5 <= elapsed_s < 11.8,
        gear=gear,
        door_lock_pulse=1.35 <= elapsed_s < 1.5 or 2.15 <= elapsed_s < 2.3 or 10.8 <= elapsed_s < 10.95,
        left_blinker_on=3.0 <= elapsed_s < 6.0 and blink_on,
        right_blinker_on=6.0 <= elapsed_s < 9.0 and blink_on,
    )


def iter_mock_samples(
    seed: int = 0,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    start_timestamp: float = DEFAULT_START_TIMESTAMP,
    *,
    scenario: Callable[[float, MockGroundTruth], MockGroundTruth] | None = None,
) -> Iterator[MockSample]:
    """Generate idle RPM jitter, discrete signatures, and synchronized motion.

    The seed selects three standard IDs and small timing jitter. Motion and
    status frames run at 20 Hz, with a static frame every fifth sample (4 Hz).
    The clock advances without waiting, and each sample's frames and ground
    truth carry the same timestamp.
    """
    if sample_count < 0:
        raise ValueError("sample_count must be nonnegative")
    if not math.isfinite(start_timestamp) or start_timestamp < 0:
        raise ValueError("start_timestamp must be finite and nonnegative")

    rng = random.Random(seed)
    rpm_rng = random.Random(f"rpm:{seed}")
    motion_id, status_id, static_id = rng.sample(range(0x100, 0x700), 3)

    for tick in range(sample_count):
        jitter = rng.uniform(-TIMESTAMP_JITTER_S, TIMESTAMP_JITTER_S) if tick else 0.0
        elapsed = tick / SAMPLE_RATE_HZ + jitter
        timestamp = start_timestamp + elapsed
        truth = _ground_truth(elapsed, timestamp, rpm_rng.uniform(-8.0, 8.0))
        if scenario is not None:
            truth = scenario(elapsed, truth)
            if truth.timestamp != timestamp:
                raise ValueError("scenario must preserve the acquisition timestamp")

        # Speed is big-endian unsigned and steering angle is little-endian signed.
        motion = (
            struct.pack(">H", round(truth.speed_mps * 100))
            + struct.pack("<h", round(truth.longitudinal_accel_mps2 * 100))
            + struct.pack(">h", round(truth.yaw_rate_deg_s * 100))
            + struct.pack("<h", round(truth.steering_angle_deg * 100))
        )

        state = (
            int(truth.brake_pressed)
            | (int(truth.door_lock_pulse) << 1)
            | (int(truth.door_open) << 2)
            | (int(truth.left_blinker_on) << 3)
            | (int(truth.right_blinker_on) << 4)
            | (truth.gear << 5)
            | (int(truth.door_unlock_pulse) << 7)
        )
        status = struct.pack("<BBBH", 0xA6, state, 0xB0 | (tick % 16), round(truth.engine_rpm))
        if truth.throttle_pct is not None:
            status += bytes([round(truth.throttle_pct)])
        status += bytes((sum(status) & 0xFF,))

        payloads = [(motion_id, motion), (status_id, status)]
        if tick % 5 == 0:
            payloads.append((static_id, b"\x5a\xc3\x00\xff"))
        frames = tuple(
            can.Message(
                timestamp=timestamp, arbitration_id=can_id, data=data, is_extended_id=False
            )
            for can_id, data in payloads
        )
        yield MockSample(truth, frames)
