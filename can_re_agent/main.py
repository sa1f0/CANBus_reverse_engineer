"""Capture, discover, compile, and verify CAN signals."""

import argparse
import math
import sys
import time
from pathlib import Path

import can
from cantools.database.errors import Error as CantoolsError

from can_re_agent.agent.orchestrator import Orchestrator
from can_re_agent.compiler.dbc_builder import compile_dbc
from can_re_agent.compiler.telemetry_ui import TelemetryDashboard, TelemetryUpdate, run_dashboard
from can_re_agent.config import FRAME_BUFFER_CAPACITY, RECEIVE_TIMEOUT_S, SOCKETCAN_CHANNEL
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.demo_scenario import demo_measurements
from can_re_agent.ingestion.mock_bus import MockGear, iter_mock_samples
from can_re_agent.sensors.ground_truth import (
    IMUSample, IMUStream, PriorLoader, SpeedSample, SpeedStream, UserPromptAdapter, streams_from_mock,
)
from can_re_agent.sensors.reference_csv import REFERENCE_HEADER, open_reference, read_samples
from can_re_agent.sim.grading import grade


def _discover_mock():
    listener = CanListener()
    agent = Orchestrator(listener, wait_until=lambda _: None)
    samples = []
    now = 100.0
    next_prompt = 104.0

    def feed(action, start, count):
        segment = list(iter_mock_samples(
            17, count, start, scenario=lambda elapsed, base: demo_measurements(action, elapsed, base)
        ))
        samples.extend(segment)
        for sample in segment:
            for frame in sample.frames:
                listener.on_message_received(frame)
        return segment

    class ReplayPrompts(UserPromptAdapter):
        def confirm(self, action, instruction):
            nonlocal now, next_prompt
            now = next_prompt
            next_prompt += 11

            def respond(_):
                nonlocal now
                feed(action, now - 2, 210)
                now += 3.8
                return "yes"

            return UserPromptAdapter(read_input=respond, clock=lambda: now).confirm(action, instruction)

    feed("idle", now, 40)
    agent.run_stationary(
        100, 102, ReplayPrompts(), stationary=lambda: True,
        reference_window=lambda start, end: (
            sample.ground_truth for sample in samples if start <= sample.ground_truth.timestamp < end
        ),
    )
    start = now + 8
    speed, imu = streams_from_mock(feed("motion", start, 240))
    return agent.run_passive(start, start + 12, speed, imu), samples


def _replay_updates(samples, rate):
    listener = CanListener()
    start = samples[0].ground_truth.timestamp
    playback_start = time.monotonic()
    next_refresh = start
    interval = 0.1 * (rate or 1)
    inertial = []
    for index, sample in enumerate(samples):
        for frame in sample.frames:
            listener.on_message_received(frame)
        truth = sample.ground_truth
        inertial.append(IMUSample(truth.timestamp, truth.longitudinal_accel_mps2, truth.yaw_rate_deg_s))
        if truth.timestamp < next_refresh and index < len(samples) - 1:
            continue
        if rate:
            delay = playback_start + (truth.timestamp - start) / rate - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        yield TelemetryUpdate(listener.snapshot(), SpeedSample(truth.timestamp, truth.speed_mps), tuple(inertial))
        inertial.clear()
        next_refresh = truth.timestamp + interval


def _demo(output: Path, rate: float) -> int:
    print("Discovering signals on the simulated CAN bus...", flush=True)
    report, samples = _discover_mock()
    compile_dbc(report, output)
    print(f"Verified DBC written to {output.resolve()}", flush=True)
    dashboard = TelemetryDashboard(output, gear_labels={gear.value: gear.name for gear in MockGear})
    run_dashboard(dashboard, _replay_updates(samples, rate))
    return 0


def _read_reference_rows(stream, now, *, since=None, columns=len(REFERENCE_HEADER)):
    for row in read_samples(stream, columns, now, now - 1 if since is None else since):
        yield (SpeedSample(row.timestamp, row.speed_mps),
               IMUSample(row.timestamp, row.longitudinal_accel_mps2, row.yaw_rate_deg_s))


def _check_receiver(notifier):
    if notifier.exception is not None:
        raise RuntimeError(f"CAN receiver failed: {notifier.exception}")


def _live_updates(listener, notifier, seconds, reference, columns):
    deadline = time.monotonic() + seconds if seconds is not None else math.inf
    latest_speed = latest_imu = None
    while True:
        _check_receiver(notifier)
        now = time.time()
        inertial = []
        for latest_speed, latest_imu in _read_reference_rows(reference, now, columns=columns):
            inertial.append(latest_imu)
        if latest_imu is not None and now - latest_imu.timestamp <= 1 and not inertial:
            inertial.append(latest_imu)
        speed = latest_speed if latest_speed is not None and now - latest_speed.timestamp <= 1 else None
        yield TelemetryUpdate(listener.snapshot(), speed, tuple(inertial))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.1, remaining))


def _live(args) -> int:
    if not sys.platform.startswith("linux"):
        print("SocketCAN live verification requires Linux and an active CAN interface.", file=sys.stderr)
        return 1
    dashboard = TelemetryDashboard(args.dbc)
    listener = CanListener(args.capacity)
    with open_reference(args.reference_csv) as (reference, columns):
        with can.Bus(interface="socketcan", channel=args.channel, fd=True, ignore_config=True) as bus:
            with can.Notifier(bus, [listener], timeout=RECEIVE_TIMEOUT_S) as notifier:
                run_dashboard(dashboard, _live_updates(listener, notifier, args.seconds, reference, columns))
    if dashboard.decoded_frames == 0:
        print("No frames matched the DBC's CAN identifiers and frame formats.", file=sys.stderr)
        return 1
    return 0


def _discover(args) -> int:
    virtual = args.channel == "virtual"
    if not virtual and not sys.platform.startswith("linux"):
        raise RuntimeError("SocketCAN discovery requires Linux and an active CAN interface")
    prior = PriorLoader.load(args.prior)
    listener = CanListener(args.capacity)
    bus_options = {} if virtual else {"fd": True}
    interface = "virtual" if virtual else "socketcan"
    with open_reference(args.reference_csv) as (reference, columns):
        with can.Bus(interface=interface, channel=args.channel, ignore_config=True, **bus_options) as bus:
            with can.Notifier(bus, [listener], timeout=RECEIVE_TIMEOUT_S) as notifier:
                _discover_session(args, listener, notifier, reference, columns, prior)
    return 0


def _discover_session(args, listener, notifier, reference, columns, prior):
    def wait_until(timestamp):
        while True:
            _check_receiver(notifier)
            remaining = timestamp - time.time()
            if remaining <= 0:
                return
            time.sleep(min(0.1, remaining))

    last_speed = None
    recent_samples = []
    last_poll = time.time() - 1

    def stationary():
        nonlocal last_speed, last_poll, recent_samples
        _check_receiver(notifier)
        now = time.time()
        recent_samples = list(read_samples(reference, columns, now, last_poll))
        last_poll = now
        if recent_samples:
            last_speed = recent_samples[-1]
        # Without a fresh independent measurement the operator keeps the simulator stationary.
        return last_speed is None or now - last_speed.timestamp > 1 or abs(last_speed.speed_mps) <= 0.5

    agent = Orchestrator(listener, prior=prior, wait_until=wait_until)
    print(f"Keep the simulator stationary and controls untouched for {args.idle_seconds:g}s of idle capture.",
          flush=True)
    if args.countdown is None:
        print("During the guided trials, answer y when complete or press Enter or n to skip.", flush=True)
    else:
        print("Press Enter to arm each trial or s to skip. Start the action at Go.", flush=True)
    start = time.time()
    prompts = UserPromptAdapter(
        clock=time.time, countdown=args.countdown, delay=lambda seconds: wait_until(time.time() + seconds),
    )
    report = agent.run_stationary(
        start, start + args.idle_seconds, prompts, stationary=stationary,
        reference_window=lambda start, end: (s for s in recent_samples if start <= s.timestamp < end),
    )
    if reference is not None:
        print(f"Passive capture for {args.motion_seconds:g}s. Run a simulated speed sweep now.", flush=True)
        start = time.time()
        end = start + args.motion_seconds
        wait_until(end)
        measurements = [(speed, imu) for speed, imu in _read_reference_rows(reference, end, since=start, columns=columns)
                        if speed.timestamp < end]
        report = agent.run_passive(start, end, SpeedStream(speed for speed, _ in measurements),
                                   IMUStream(imu for _, imu in measurements))
    _check_receiver(notifier)
    compile_dbc(report, args.output)
    print(f"Verified DBC written to {args.output.resolve()}", flush=True)
    print(f"{len(report.high_confidence)} verified, {len(report.flagged)} flagged", flush=True)
    run_dashboard(TelemetryDashboard(args.output), _live_updates(listener, notifier, args.seconds, reference, columns))


def _capture(channel: str, seconds: float, capacity: int) -> int:
    if not sys.platform.startswith("linux"):
        print("SocketCAN capture requires Linux and an active CAN interface.", file=sys.stderr)
        return 1

    listener = CanListener(capacity)
    try:
        with can.Bus(interface="socketcan", channel=channel, ignore_config=True) as bus:
            with can.Notifier(bus, [listener], timeout=RECEIVE_TIMEOUT_S) as notifier:
                deadline = time.monotonic() + seconds
                while notifier.exception is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(remaining, RECEIVE_TIMEOUT_S))
            if notifier.exception is not None:
                print(f"CAN receiver failed on {channel}: {notifier.exception}", file=sys.stderr)
                return 1
    except (can.CanError, OSError) as exc:
        print(f"SocketCAN capture failed on {channel}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    snapshot = listener.snapshot()
    print(
        f"{channel}: {snapshot.received_count} received, {len(snapshot.frames)} retained, "
        f"{snapshot.evicted_count} evicted from the ring buffer"
    )
    if not snapshot.frames:
        print("No CAN traffic received during the capture window.", file=sys.stderr)
        return 1

    for frame in snapshot.frames[-5:]:
        width = 8 if frame.is_extended_id else 3
        kind = "ERR " if frame.is_error_frame else "RTR " if frame.is_remote_frame else ""
        print(
            f"{frame.timestamp:.6f}  {frame.arbitration_id:0{width}X}  "
            f"[{frame.dlc}]  {kind}{frame.data.hex(' ').upper()}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="receive CAN frames from Linux SocketCAN")
    capture.add_argument("--channel", default=SOCKETCAN_CHANNEL)
    capture.add_argument("--seconds", type=float, default=5.0)
    capture.add_argument("--capacity", type=int, default=FRAME_BUFFER_CAPACITY)
    demo = commands.add_parser("demo", help="discover, compile and play back simulated telemetry")
    demo.add_argument("--output", type=Path, default=Path("discovered.dbc"))
    demo.add_argument("--rate", type=float, default=8, help="playback speed multiplier (0 skips pacing)")
    live = commands.add_parser("live", help="verify a DBC against a live Linux SocketCAN bus")
    live.add_argument("--dbc", type=Path, required=True)
    live.add_argument("--channel", default=SOCKETCAN_CHANNEL)
    live.add_argument("--seconds", type=float, help="stop after this many seconds")
    live.add_argument("--capacity", type=int, default=FRAME_BUFFER_CAPACITY)
    live.add_argument("--reference-csv", type=Path, help="optional synchronized sensor CSV (may grow during capture)")
    discover = commands.add_parser("discover", help="learn signals interactively and verify the new DBC")
    discover.add_argument("--channel", default=SOCKETCAN_CHANNEL, help="SocketCAN interface or virtual for in-process tests")
    discover.add_argument("--output", type=Path, default=Path("discovered.dbc"))
    discover.add_argument("--idle-seconds", type=float, default=5)
    discover.add_argument("--countdown", type=float, metavar="SECONDS", help="arm each trial with Enter, then capture for SECONDS after 3-2-1")
    discover.add_argument("--prior", type=Path, help="optional reference DBC checked against discoveries")
    discover.add_argument("--reference-csv", type=Path, help="optional synchronized speed and IMU CSV")
    discover.add_argument("--motion-seconds", type=float, default=20, help="passive capture duration when a CSV is supplied")
    discover.add_argument("--seconds", type=float, help="stop the verifier after this many seconds")
    discover.add_argument("--capacity", type=int, default=FRAME_BUFFER_CAPACITY)
    grader = commands.add_parser("grade", help="score a discovery DBC against simulator truth")
    grader.add_argument("--dbc", type=Path, required=True)
    grader.add_argument("--truth", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "demo":
        if not math.isfinite(args.rate) or args.rate < 0:
            demo.error("--rate must be finite and nonnegative")
    elif args.command in ("capture", "live", "discover"):
        bus_parser = {"capture": capture, "live": live, "discover": discover}[args.command]
        if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
            bus_parser.error("--seconds must be finite and positive")
        if args.capacity <= 0:
            bus_parser.error("--capacity must be positive")
        if args.command == "discover":
            for option, duration in (("--idle-seconds", args.idle_seconds), ("--motion-seconds", args.motion_seconds)):
                if not math.isfinite(duration) or duration <= 0:
                    discover.error(f"{option} must be finite and positive")
            if args.countdown is not None and (not math.isfinite(args.countdown) or args.countdown <= 0):
                discover.error("--countdown must be finite and positive")

    try:
        if args.command == "grade":
            grade(args.dbc, args.truth)
            return 0
        if args.command == "demo":
            return _demo(args.output, args.rate)
        if args.command == "live":
            return _live(args)
        if args.command == "discover":
            return _discover(args)
        return _capture(args.channel, args.seconds, args.capacity)
    except (can.CanError, CantoolsError, OSError, ValueError, RuntimeError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
