"""Exercise vehicle controls, randomized traffic, paired references and DBC grading."""

import io
import json
import math
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import can
from cantools.database import dump_file
from cantools.database.can import Database

from can_re_agent.agent.orchestrator import Orchestrator
from can_re_agent.compiler.dbc_builder import compile_dbc
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.sensors.ground_truth import IMUStream, SpeedStream, UserConfirmation
from can_re_agent import main
from can_re_agent.sensors.reference_csv import ReferenceSample, open_reference, read_samples, reference_writer
from can_re_agent.sim import vcan_car as sim
from can_re_agent.sim.layout import CORE_NAMES, generate_layout


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)

    def test_random_layout_is_reproducible_and_strictly_packable(self):
        first = generate_layout(53)
        self.assertEqual(generate_layout(53), first)
        with patch("can_re_agent.sim.layout.secrets.randbits", side_effect=[53, 54]):
            self.assertEqual(generate_layout(), first)
            self.assertNotEqual(generate_layout().signals, first.signals)
        layouts = [generate_layout(seed) for seed in range(24)]
        for name in CORE_NAMES:
            fields = [layout.signals[name] for layout in layouts]
            self.assertGreater(len({f.arbitration_id for f in fields}), 1)
            self.assertGreater(len({f.start_bit for f in fields}), 1)
            if name == "gear_selector":
                self.assertTrue(all(f.start_bit % 8 == 0 and f.byte_order == "little_endian"
                                    and (f.scale, f.offset) == (1, 0) for f in fields))
            else:
                self.assertEqual({f.byte_order for f in fields}, {"little_endian", "big_endian"})
                self.assertGreater(len({(f.scale, f.offset) for f in fields}), 1)
        for layout in layouts:
            Database(messages=[m for _, m in layout.messages()], strict=True)
            self.assertEqual(set(layout.signals), CORE_NAMES)
            ids = {d.arbitration_id for d in layout.decoys}
            self.assertTrue(20 <= len(ids) == len(layout.decoys) <= 25)
            self.assertTrue(ids.isdisjoint(f.arbitration_id for f in layout.signals.values()))

    def test_decoy_rates_drift_checksums_and_rollovers(self):
        layout = generate_layout(9)
        traffic = sim.Traffic(layout)
        vehicle = sim.Vehicle()
        received = defaultdict(list)
        for tick in range(3000):
            elapsed = tick / 100
            values, _ = vehicle.sample(elapsed, elapsed)
            for frame in traffic.frames(tick, elapsed, elapsed, values):
                received[frame.arbitration_id].append(frame.data)
        self.assertTrue(400 <= sum(map(len, received.values())) / 30 <= 600)
        for ecu in layout.decoys:
            rows = received[ecu.arbitration_id]
            self.assertEqual(len(rows), 30 * ecu.rate_hz)
            self.assertTrue(all(len(p) == 8 and p[-1] == sum(p[:-1]) % 256 for p in rows))
            mask = (1 << ecu.counter_bits) - 1
            self.assertEqual([p[6] & mask for p in rows], [i & mask for i in range(len(rows))])
            if ecu.counter_bits == 4:
                self.assertEqual({p[6] >> 4 for p in rows}, {11})
            self.assertTrue(all(len({p[i] for p in rows}) > 1 for i in range(4)))
            self.assertGreater(len({bytes(p[4:6]) for p in rows}), 1)

    def test_controls_and_auto_drive_on_wire(self):
        layout = generate_layout(17)
        traffic, vehicle = sim.Traffic(layout), sim.Vehicle()
        db = Database(messages=[m for _, m in layout.messages()])

        def decode(t):
            physical, ref = vehicle.sample(t, 1000 + t)
            decoded = {}
            for frame in traffic.frames(0, t, ref.timestamp, physical):
                if frame.arbitration_id in core_ids:
                    decoded.update(db.decode_message(frame.arbitration_id, frame.data))
            for name, value in physical.items():
                self.assertAlmostEqual(decoded[name], value, delta=abs(layout.signals[name].scale) / 2 + 1e-8)
            return decoded, ref

        core_ids = {m.frame_id for m in db.messages}
        for key, name in (("d", "door_open"), ("b", "brake_switch"), ("l", "lock"), ("u", "unlock")):
            vehicle.control(key, 0)
            self.assertEqual(decode(0.1)[0][name], 1)
            if key in ("l", "u"):
                self.assertEqual(decode(0.21)[0][name], 0)
        for key in ("left", "right"):
            vehicle.control(key, 1)
            self.assertEqual(decode(1.1)[0][key + "_blinker"], 1)
            self.assertEqual(decode(1.5)[0][key + "_blinker"], 0)
        for gear in (1, 2):
            vehicle.control("g", 2)
            self.assertEqual(decode(2)[0]["gear_selector"], gear)
        vehicle.control("r", 2)
        vehicle.control("s", 2)
        self.assertGreater(decode(3)[0]["neutral_rpm"], 1500)
        steering = layout.signals["steering"]

        def check_steering_range(angles):
            counts = [round((angle - steering.offset) / steering.scale) for angle in angles]
            self.assertLess(min(counts), -(1 << 14))
            self.assertGreaterEqual(max(counts), 1 << 14)

        check_steering_range([decode(3)[0]["steering"], decode(5)[0]["steering"]])
        vehicle.control("a", 10)
        moving = [decode(10 + i / 10) for i in range(201)]
        check_steering_range([data["steering"] for data, _ in moving])
        self.assertEqual(moving[-1][1].speed_mps, 0)
        self.assertGreater(max(ref.speed_mps for _, ref in moving), 10)
        self.assertTrue(any(data["brake_switch"] and ref.longitudinal_accel_mps2 < -1 for data, ref in moving))
        self.assertTrue(any(data["throttle"] > 10 and ref.longitudinal_accel_mps2 > 1 for data, ref in moving))
        self.assertGreater(max(ref.yaw_rate_deg_s for _, ref in moving), 3)
        self.assertLess(min(ref.yaw_rate_deg_s for _, ref in moving), -3)
        for (data, ref), (_, previous) in zip(moving[1:], moving):
            self.assertAlmostEqual((ref.speed_mps - previous.speed_mps) / 0.1,
                                   (ref.longitudinal_accel_mps2 + previous.longitudinal_accel_mps2) / 2, delta=0.01)

    def test_virtual_cli_exports_synchronized_appendable_reference(self):
        reference, truth = self.directory / "ref.csv", self.directory / "truth.json"
        args = ["--channel", "virtual", "--seed", "42", "--reference-csv", str(reference),
                "--truth-out", str(truth)]
        now = 0.0
        stop = 0.11

        def sleep(duration):
            nonlocal now
            now += duration
            if now >= stop:
                raise KeyboardInterrupt

        wall = lambda: 1700000000 + now
        clock = SimpleNamespace(time=wall, monotonic=lambda: now, sleep=sleep)
        with can.Bus(interface="virtual", channel="virtual", ignore_config=True) as receiver:
            with patch.object(sim, "time", clock), patch.object(sys, "stdin", io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertEqual(sim.main(args), 0)
                now, stop = 1.0, 1.11
                self.assertEqual(sim.main(args), 0)
            frames = list(iter(lambda: receiver.recv(0), None))

        layout = json.loads(truth.read_text())
        rpm = layout["signals"]["neutral_rpm"]
        with open_reference(reference) as (stream, columns):
            refs = list(read_samples(stream, columns, math.inf, 0))
        self.assertGreaterEqual(len(refs), 10)
        self.assertEqual(len({r.timestamp for r in refs}), len(refs))
        self.assertTrue(any(r.timestamp >= 1700000001 for r in refs))
        on_wire = {f.timestamp: f for f in frames if f.arbitration_id == rpm["arbitration_id"]}
        for ref in refs:
            self.assertTrue(any(f.timestamp == ref.timestamp for f in frames))
            self.assertEqual((ref.speed_mps, ref.steering_angle_deg), (0, 0))
        self.assertTrue(on_wire.keys() & {r.timestamp for r in refs})
        for ref in refs:
            if ref.timestamp in on_wire:
                payload = on_wire[ref.timestamp].data
                little = rpm["byte_order"] == "little_endian"
                shift = rpm["start_bit"] if little else 64 - (rpm["start_bit"] ^ 7) - rpm["bit_length"]
                raw = (int.from_bytes(payload, "little" if little else "big") >> shift) % (1 << rpm["bit_length"])
                self.assertAlmostEqual(raw * rpm["scale"] + rpm["offset"], ref.engine_rpm, delta=rpm["scale"] / 2)

    def test_randomized_vehicle_discovery_with_25_decoys(self):
        for seed in (42, 68, 69):
            with self.subTest(seed=seed):
                self._check_discovery(seed)

    def _check_discovery(self, seed):
        layout = generate_layout(seed)
        self.assertEqual(len(layout.decoys), 25)
        vehicle, traffic = sim.Vehicle(), sim.Traffic(layout)
        listener = CanListener()
        reference = self.directory / f"live_ref_{seed}.csv"
        tick = 0
        scripts = {
            "door_open": [(20, "d"), (210, "d")], "lock": [(35, "l")], "unlock": [(40, "u")],
            "left_blinker": [(25, "left"), (315, "left")],
            "right_blinker": [(25, "right"), (315, "right")],
            "brake_switch": [(30, "b"), (245, "b")],
            "neutral_rpm": [(20, "r")], "steering": [(20, "s")],
        }
        with (sim.open_bus("virtual") as tx, sim.open_bus("virtual") as rx,
              reference_writer(reference, require_full=True) as append):
            def advance(until, actions=()):
                nonlocal tick
                controls = dict(actions)
                while tick < round(until * 100):
                    elapsed = tick / 100
                    if tick in controls:
                        vehicle.control(controls[tick], elapsed)
                    traffic.transmit(tx, vehicle, tick, elapsed, elapsed, append)
                    for frame in iter(lambda: rx.recv(0), None):
                        listener.on_message_received(frame)
                    tick += 1

            class Prompts:
                def confirm(self, action, instruction):
                    start = tick + 200
                    script = scripts.get(action, [])
                    if action == "gear_selector":
                        # Start at park each time. End in neutral after three distinct states.
                        while vehicle.gear != 0:
                            vehicle.control("g", tick / 100)
                        script = [(30, "g"), (105, "g"), (180, "g"), (255, "g"), (330, "g"), (405, "g")]
                    advance(start / 100 + 5, [(start + dt, key) for dt, key in script])
                    return UserConfirmation(action, start / 100, tick / 100)

            def window(start, end):
                with open_reference(reference) as (stream, columns):
                    return list(read_samples(stream, columns, end, start))

            agent = Orchestrator(listener, wait_until=advance)
            agent.run_stationary(0, 5, Prompts(), stationary=lambda: True,
                                 reference_window=window)
            start = tick / 100
            advance(start + 20, [(tick, "a")])
            motion = window(start, start + 20)
            report = agent.run_passive(start, start + 20, SpeedStream(motion), IMUStream(motion))
        dbc, truth = self.directory / "discovered.dbc", self.directory / "truth.json"
        compile_dbc(report, dbc)
        truth.write_text(json.dumps(layout.truth()))
        with patch.object(sys, "argv", ["main", "grade", "--dbc", str(dbc), "--truth", str(truth)]):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main.main(), 0)
        self.assertFalse(report.flagged, report.flagged)
        self.assertIn("11/11 (100.0%)", output.getvalue(),
                      str(report.high_confidence["speed"]) + "\n" + output.getvalue())
        print(f"Seed {seed}: {output.getvalue().splitlines()[-1]}")

    def test_grade_command_scores_exact_missing_and_miscalibrated_signals(self):
        layout = generate_layout(7)
        truth = self.directory / "truth.json"
        truth.write_text(json.dumps(layout.truth()))
        dbc = self.directory / "discovered.dbc"
        messages = [m for _, m in layout.messages()]

        def grade():
            dump_file(Database(messages=messages), dbc)
            with patch.object(sys, "argv", ["main", "grade", "--dbc", str(dbc), "--truth", str(truth)]):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main.main(), 0)
            return output.getvalue()

        self.assertIn("11/11 (100.0%)", grade())
        messages[0].signals.remove(messages[0].get_signal_by_name("door_open"))
        messages[-1].get_signal_by_name("speed").scale *= 1.25
        messages[-2].frame_id = 0x01
        output = grade()
        self.assertIn("7/11 (63.6%)", output)
        self.assertIn("25%", output)
        self.assertIn("missing", output)
        self.assertIn("gear_selector", output)

    def test_append_preserves_existing_four_column_csv_and_rejects_partial_tail(self):
        path = self.directory / "legacy.csv"
        path.write_text(",".join(main.REFERENCE_HEADER) + "\n")
        with reference_writer(path) as append:
            append(ReferenceSample(101, 12, 1, 2, 1350, 15, 6))
        with open_reference(path) as (stream, columns):
            self.assertEqual(list(read_samples(stream, columns, 101, 100)), [ReferenceSample(101, 12, 1, 2)])
        with path.open("a") as stream:
            stream.write("102,")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "incomplete line"), reference_writer(path):
            self.fail("writer accepted an incomplete CSV")
        self.assertEqual(path.read_bytes(), before)
