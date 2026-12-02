"""Deterministic stationary trials and motion for simulated sessions."""

import math
from dataclasses import replace

from can_re_agent.ingestion.mock_bus import MockGear, MockGroundTruth


def demo_measurements(action: str, elapsed: float, base: MockGroundTruth) -> MockGroundTruth:
    """Produce independent observations for an action cued two seconds into a segment."""
    if action == "motion":
        pedal = 40 + 8 * math.sin(elapsed) if base.longitudinal_accel_mps2 > 0 else 0
        return replace(base, throttle_pct=pedal)

    elapsed -= 2
    active = 0.2 < elapsed < 3.4
    rpm = base.engine_rpm - 150 * base.speed_mps
    pedal = 0.0
    gear = MockGear.PARK
    if action == "gear_selector" and elapsed > 0.2:
        gear = (MockGear.REVERSE if elapsed < 1.1 else MockGear.NEUTRAL if elapsed < 2.0
                else MockGear.DRIVE if elapsed < 3.0 else MockGear.NEUTRAL)
    if action in ("neutral_rpm", "neutral_idle"):
        gear = MockGear.NEUTRAL
        if action == "neutral_rpm" and active:
            rpm += 700 + 500 * math.sin(2 * elapsed)
            pedal = 20 + 18 * math.sin(3 * elapsed)

    blink = active and (elapsed - 0.2) % 1 < 0.5
    pulse = 0.2 < elapsed < 0.36
    return replace(
        base, speed_mps=0, yaw_rate_deg_s=0, longitudinal_accel_mps2=0,
        door_open=action == "door_open" and active,
        brake_pressed=action == "brake_switch" and active,
        door_lock_pulse=action == "lock" and pulse,
        door_unlock_pulse=action == "unlock" and pulse,
        left_blinker_on=action == "left_blinker" and blink,
        right_blinker_on=action == "right_blinker" and blink, gear=gear,
        engine_rpm=rpm, throttle_pct=pedal,
        steering_angle_deg=12 * math.sin(2 * elapsed) if action == "steering" and active else 0,
    )
