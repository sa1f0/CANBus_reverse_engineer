"""Drive a synthetic vehicle on a Linux vcan interface or an in-process virtual bus."""

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import can

from can_re_agent.sensors.reference_csv import ReferenceSample, reference_writer
from can_re_agent.sim.layout import generate_layout


@dataclass
class Vehicle:
    door: bool = False
    locked: bool = False
    brake: bool = False
    gear: int = 0
    indicator: str = ""
    indicator_start: float = 0
    lock_until: float = -math.inf
    unlock_until: float = -math.inf
    rev_start: float = -math.inf
    sweep_start: float = -math.inf
    drive_start: float = -math.inf

    def control(self, key, now):
        if key == "d":
            self.door = not self.door
        elif key in ("l", "u"):
            self.locked = key == "l"
            self.lock_until = now + 0.2 if self.locked else now
            self.unlock_until = now if self.locked else now + 0.2
        elif key in ("left", "right"):
            self.indicator = "" if self.indicator == key else key
            self.indicator_start = now
        elif now - self.drive_start >= 20:
            if key == "b":
                self.brake = not self.brake
            elif key == "g":
                self.gear = (self.gear + 1) % 4
            elif key == "r" and self.gear == 2:
                self.rev_start = now
            elif key == "s":
                self.sweep_start = now
            elif key == "a":
                self.gear, self.brake = 3, False
                self.sweep_start = self.rev_start = -math.inf
                self.drive_start = now

    def sample(self, elapsed, timestamp):
        speed = accel = pedal = angle = 0.0
        brake = self.brake
        # Small combustion-speed variation persists during idle.
        rpm = 760 + 2.8 * math.sin(7 * elapsed) + 1.8 * math.sin(13 * elapsed)
        drive = elapsed - self.drive_start
        if 0 <= drive < 20:
            # Half-cosine velocity ramps have zero acceleration at each join.
            for start, stop, low, high in ((0, 6, 0, 12), (6, 10, 12, 2),
                                           (10, 15, 2, 14), (15, 20, 14, 0)):
                if drive < stop:
                    phase = math.pi * (drive - start) / (stop - start)
                    speed = low + (high - low) * (1 - math.cos(phase)) / 2
                    accel = (high - low) * math.pi * math.sin(phase) / (2 * (stop - start))
                    pedal = 18 * max(0, accel)
                    brake = high < low
                    break
            if 7 < drive < 13:
                # Turn through both directions during the slow part of the maneuver.
                phase = math.tau * (drive - 7) / 6
                angle = 400 * math.sin(phase) ** 3
            rpm += 65 * speed + 10 * pedal
        else:
            rev = elapsed - self.rev_start
            if self.gear == 2 and 0 <= rev < 4:
                # RPM lags the pedal during a stationary throttle blip.
                pedal = 65 * math.sin(math.pi * min(1, rev / 3)) ** 2
                rpm += 2300 * math.sin(math.pi * rev / 4) ** 2
            sweep = elapsed - self.sweep_start
            if 0 <= sweep < 4:
                angle = 400 * math.sin(math.tau * sweep / 4)
        yaw = math.degrees(speed / 2.7 * math.tan(math.radians(angle / 15)))
        ref = ReferenceSample(timestamp, speed, accel, yaw, rpm, pedal, angle)
        blink = (elapsed - self.indicator_start) % 0.8 < 0.4
        values = dict(door_open=int(self.door), lock=int(elapsed < self.lock_until),
                      unlock=int(elapsed < self.unlock_until), brake_switch=int(brake),
                      left_blinker=int(blink and self.indicator == "left"),
                      right_blinker=int(blink and self.indicator == "right"),
                      gear_selector=self.gear, neutral_rpm=rpm, throttle=pedal, steering=angle, speed=speed)
        return values, ref


def _decoy_payload(ecu, elapsed, sequence):
    # Four independent temperature channels in deg C + 40, battery in mV.
    phase = ecu.sensor_phase
    temps = [round(base + 40 + 4 * math.sin(phase + elapsed / period))
             for base, period in ((88, 9), (97, 17), (36, 7), (22, 31))]
    millivolts = round(13850 + 95 * math.sin(phase + elapsed * 0.4))
    counter = (0xB0 | (sequence % 16)) if ecu.counter_bits == 4 else sequence % 256
    data = bytes(temps) + millivolts.to_bytes(2, "little") + bytes([counter])
    return data + bytes([sum(data) % 256])


class Traffic:
    def __init__(self, layout):
        self.core = list(layout.messages())
        self.decoys = layout.decoys
        self.counts = dict.fromkeys((ecu.arbitration_id for ecu in self.decoys), 0)

    def transmit(self, bus, vehicle, tick, elapsed, timestamp, append):
        values, ref = vehicle.sample(elapsed, timestamp)
        for frame in self.frames(tick, elapsed, timestamp, values):
            bus.send(frame, timeout=0.05)
        if append and tick % 2 == 0:
            append(ref)
        return values, ref

    def frames(self, tick, elapsed, timestamp, values):
        for rate, message in self.core:
            if tick % (100 // rate) == 0:
                payload = message.encode({sig.name: values[sig.name] for sig in message.signals})
                yield can.Message(timestamp=timestamp, arbitration_id=message.frame_id,
                                  data=payload, is_extended_id=False)
        for ecu in self.decoys:
            if tick % (100 // ecu.rate_hz) == ecu.phase:
                seq = self.counts[ecu.arbitration_id]
                payload = _decoy_payload(ecu, elapsed, seq)
                self.counts[ecu.arbitration_id] = seq + 1
                yield can.Message(timestamp=timestamp, arbitration_id=ecu.arbitration_id,
                                  data=payload, is_extended_id=False)


def _run(bus, layout, append, screen=None):
    vehicle, traffic = Vehicle(), Traffic(layout)
    arrows = {}
    if screen is not None:
        import curses
        screen.nodelay(True)
        screen.keypad(True)
        curses.set_escdelay(25)
        arrows = {curses.KEY_LEFT: "left", curses.KEY_RIGHT: "right"}
    start = time.monotonic()
    tick = 0
    next_render = 0
    while True:
        elapsed = time.monotonic() - start
        # Skip missed slots after scheduler stalls instead of flooding the bus.
        tick = max(tick, int(elapsed * 100))
        if screen is not None:
            key = screen.getch()
            while key != -1:
                action = arrows.get(key, chr(key).lower() if 0 <= key < 128 else "")
                if action == "q":
                    return
                vehicle.control(action, elapsed)
                key = screen.getch()
        values, ref = traffic.transmit(bus, vehicle, tick, elapsed, time.time(), append)
        if screen is not None and elapsed >= next_render:
            remaining = max(0, 20 - (elapsed - vehicle.drive_start))
            lines = (
                f"Virtual vehicle   {bus.channel_info}   Auto-drive {remaining:.1f}s",
                f"Gear {'PRND'[vehicle.gear]}   Speed {ref.speed_mps:5.1f} m/s   RPM {ref.engine_rpm:4.0f}"
                f"   Throttle {ref.throttle_pct:.0f}%   Brake {'on' if values['brake_switch'] else 'off'}",
                f"Steering {ref.steering_angle_deg:+6.1f} deg   Yaw {ref.yaw_rate_deg_s:+5.1f} deg/s"
                f"   Accel {ref.longitudinal_accel_mps2:+4.1f} m/s^2",
                f"Door {'open' if vehicle.door else 'closed'}   {'Locked' if vehicle.locked else 'Unlocked'}"
                f"   Indicator {vehicle.indicator or 'off'}",
                "", "D door   L/U lock/unlock   Left/Right blinker   B brake toggle",
                "G cycle P/R/N/D   R rev in N   S steering sweep   A drive 20s   Q quit",
            )
            screen.erase()
            height, width = screen.getmaxyx()
            for row, line in enumerate(lines[:height]):
                if width > 1:
                    screen.addnstr(row, 0, line, width - 1)
            screen.refresh()
            next_render = elapsed + 0.1
        tick += 1
        time.sleep(max(0, start + tick / 100 - time.monotonic()))


def open_bus(channel):
    if channel == "virtual":
        return can.Bus(interface="virtual", channel=channel, preserve_timestamps=True, ignore_config=True)
    if not sys.platform.startswith("linux"):
        raise ValueError("SocketCAN simulation requires Linux, or use --channel virtual")
    result = subprocess.run(["ip", "-json", "-details", "link", "show", "dev", channel],
                            capture_output=True, text=True, check=False)
    links = json.loads(result.stdout) if result.returncode == 0 else []
    if not links or links[0].get("linkinfo", {}).get("info_kind") != "vcan":
        raise ValueError(f"{channel!r} must be a Linux vcan interface")
    return can.Bus(interface="socketcan", channel=channel, ignore_config=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="vcan0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--truth-out", type=Path, default=Path("truth.json"), help="grading layout (default: truth.json)")
    args = parser.parse_args(argv)
    if args.reference_csv and args.reference_csv.resolve() == args.truth_out.resolve():
        parser.error("reference CSV and truth JSON require distinct paths")
    layout = generate_layout(args.seed)
    try:
        with open_bus(args.channel) as bus, reference_writer(args.reference_csv, require_full=True) as append:
            args.truth_out.write_text(json.dumps(layout.truth(), indent=2) + "\n", encoding="utf-8")
            if sys.stdin.isatty() and sys.stdout.isatty():
                import curses
                curses.wrapper(lambda screen: _run(bus, layout, append, screen))
            else:
                print(f"Transmitting idle traffic on {args.channel}. Ctrl+C to exit.", flush=True)
                _run(bus, layout, append)
    except KeyboardInterrupt:
        return 0
    except (OSError, can.CanError, ValueError, ImportError) as exc:
        print(f"vcan_car: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
