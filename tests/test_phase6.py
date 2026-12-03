"""End-to-end guided and passive discovery on seeded CAN replay."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from can_re_agent.agent.orchestrator import Mode, Orchestrator
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.demo_scenario import demo_measurements
from can_re_agent.ingestion.mock_bus import iter_mock_samples
from can_re_agent.sensors.ground_truth import IMUStream, PriorLoader, UserPromptAdapter, streams_from_mock


class Replay:
    order = ["door_open", "lock", "unlock", "left_blinker", "right_blinker",
             "brake_switch", "gear_selector", "neutral_rpm", "steering"]

    def __init__(self, fault="", prior=None):
        self.listener = CanListener()
        self.agent = Orchestrator(self.listener, prior=prior, wait_until=lambda _: None)
        self.calls = []
        self.fault = fault
        self.now = 100.
        self.refs = []
        self.feed("idle", 100., 40)

    def feed(self, action, start, count):
        def scenario(t, base):
            if action in ("confounded", "confounded_indicator"):
                door = demo_measurements("door_open", t, base)
                if action == "confounded_indicator":
                    return replace(door, left_blinker_on=door.door_open)
                return replace(door, brake_pressed=door.door_open)
            if action in ("steady_left", "steady_right"):
                idle = demo_measurements("idle", t, base)
                active = 2.2 < t < 5.4
                return replace(idle, left_blinker_on=active and action == "steady_left",
                               right_blinker_on=active and action == "steady_right")
            return demo_measurements(action, t, base)

        samples = list(iter_mock_samples(17, count, start, scenario=scenario))
        for sample in samples:
            for f in sample.frames:
                self.listener.on_message_received(f)
        self.refs.extend(s.ground_truth for s in samples)
        self.motion_id, self.status_id = (m.arbitration_id for m in samples[0].frames[:2])
        return samples

    def stationary(self):
        replay = self

        class Prompts(UserPromptAdapter):
            def confirm(self, action, instruction):
                prompt = 104 + 11 * len(replay.calls)
                replay.now = prompt
                def respond(text):
                    if isinstance(replay.fault, dict):
                        actual = replay.fault.get(action, action)
                    else:
                        actual = replay.fault if not replay.calls and replay.fault else action
                    replay.calls.append((action, text))
                    replay.feed(actual, prompt - 2, 210)
                    replay.now = prompt + 3.8
                    return "yes"
                return UserPromptAdapter(clock=lambda: replay.now, read_input=respond).confirm(action, instruction)

        return self.agent.run_stationary(100, 102, Prompts(), stationary=lambda: True,
            reference_window=lambda a, b: (s for s in self.refs if a <= s.timestamp < b))

    def passive(self, invert_yaw=False):
        start = self.now + 8
        samples = self.feed("motion", start, 240)
        speeds, imu = streams_from_mock(samples)
        if invert_yaw:
            imu = IMUStream(replace(s, yaw_rate_deg_s=-s.yaw_rate_deg_s) for s in imu)
        calls = list(self.calls)
        report = self.agent.run_passive(start, start + 12, speeds, imu)
        assert self.calls == calls
        return report


class PhaseSixTests(unittest.TestCase):
    def test_countdown_intersects_door_candidates_across_exactly_two_attempts(self):
        replay = Replay()
        now = 100.0
        actions = iter(("confounded", "confounded_indicator"))

        def wait_until(end):
            nonlocal now
            now = max(now, end)

        def delay(seconds):
            if seconds == 4:
                replay.feed(next(actions), now - 2, 215)
            wait_until(now + seconds)

        prompts = UserPromptAdapter(clock=lambda: now, countdown=4, delay=delay,
                                    read_input=lambda text: "" if "Open one closed door" in text else "s")
        replay.agent.wait_until = wait_until
        with redirect_stdout(io.StringIO()):
            report = replay.agent.run_stationary(100, 102, prompts, stationary=lambda: True)
        attempts = [a for a in report.attempts if a.action == "door_open"]
        self.assertEqual(len(attempts), 2)
        self.assertEqual({f.start_bit for f in attempts[0].alternatives}, {8, 10})
        self.assertEqual([f.start_bit for f in attempts[1].alternatives], [10])
        self.assertEqual(report.high_confidence["door_open"].candidate.start_bit, 10)

    def test_complete_offline_session_recovers_fields_and_verifies_polarity(self):
        replay = Replay()
        guided = replay.stationary()
        self.assertEqual([name for name, _ in replay.calls], replay.order)
        self.assertEqual(guided.mode, Mode.PASSIVE)
        self.assertIn("steering", guided.flagged)
        report = replay.passive()
        self.assertEqual(report.mode, Mode.COMPLETE)
        self.assertFalse(report.flagged, report.flagged)
        expected = {"door_open": (10, 1), "lock": (9, 1), "unlock": (15, 1),
                    "left_blinker": (11, 1), "right_blinker": (12, 1), "brake_switch": (8, 1),
                    "gear_selector": (13, 2), "neutral_rpm": (24, 16), "throttle": (40, 8),
                    "steering": (48, 16), "speed": (7, 16)}
        self.assertEqual(set(report.high_confidence), set(expected))
        for name, layout in expected.items():
            f = report.high_confidence[name].candidate
            self.assertEqual((f.start_bit, f.bit_length), layout, name)
            self.assertEqual(f.message_key.arbitration_id,
                             replay.motion_id if name in ("speed", "steering") else replay.status_id)
        self.assertAlmostEqual(report.high_confidence["speed"].candidate.scale, 0.01, places=4)
        self.assertTrue(report.high_confidence["steering"].candidate.is_signed)
        for name in ("left_blinker", "right_blinker", "steering", "brake_switch", "throttle"):
            self.assertTrue(report.high_confidence[name].evidence)

    def test_no_transition_and_confounded_bits_request_targeted_retries(self):
        for fault, expected in (("idle", "No expected"), ("confounded", "Confounded")):
            with self.subTest(fault=fault):
                replay = Replay(fault)
                report = replay.stationary()
                self.assertEqual([name for name, _ in replay.calls], ["door_open"] + replay.order)
                self.assertIn(expected, replay.calls[1][1])
                self.assertIn(expected, report.attempts[0].reason)
                self.assertIn("door_open", report.high_confidence)
                self.assertEqual(report.high_confidence["door_open"].candidate.start_bit, 10)

    def test_dbc_prior_conflict_and_reversed_yaw_remain_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.dbc"
            path.write_text('VERSION ""\nNS_ :\nBS_:\nBU_: Ref\nBO_ 12 Motion: 8 Ref\n'
                            ' SG_ VehicleSpeed : 7|16@0+ (0.02,0) [0|100] "m/s" Ref\n', encoding="ascii")
            replay = Replay(prior=PriorLoader.load(path))
        replay.stationary()
        report = replay.passive(invert_yaw=True)
        self.assertIn("scale: observed", " ".join(report.flagged["speed"].reasons))
        self.assertIn("message_key: observed", " ".join(report.flagged["speed"].reasons))
        self.assertIn("steering polarity", report.flagged["steering"].reasons[0])
        self.assertNotIn("speed", report.high_confidence)
        self.assertNotIn("steering", report.high_confidence)

    def test_persistent_mistake_blocks_dependents_and_shared_indicator_is_flagged(self):
        replay = Replay({"door_open": "idle", "right_blinker": "left_blinker", "neutral_rpm": "idle"})
        report = replay.stationary()
        calls = [name for name, _ in replay.calls]
        self.assertEqual(calls.count("door_open"), 2)
        self.assertEqual(calls.count("lock"), 1)
        self.assertEqual(calls.count("unlock"), 1)
        self.assertIn("No expected", report.flagged["door_open"].reasons[0])
        self.assertIn("lock", report.high_confidence)
        self.assertIn("unlock", report.high_confidence)
        for side in ("left_blinker", "right_blinker"):
            self.assertEqual(calls.count(side), 2)
            self.assertIn("isolation failed", " ".join(report.flagged[side].reasons))
        self.assertIn("neutral state", " ".join(report.flagged["neutral_rpm"].reasons))

    def test_steady_blinkers_still_require_opposite_side_isolation(self):
        for right, isolated in (("steady_right", True), ("steady_left", False)):
            with self.subTest(right=right):
                replay = Replay({"left_blinker": "steady_left", "right_blinker": right})
                report = replay.stationary()
                for name, bit in (("left_blinker", 11), ("right_blinker", 12)):
                    if isolated:
                        self.assertEqual(report.high_confidence[name].candidate.start_bit, bit)
                    else:
                        self.assertIn("isolation failed", " ".join(report.flagged[name].reasons))

    def test_passive_checks_reject_opposite_longitudinal_acceleration(self):
        replay = Replay()
        replay.stationary()
        start = replay.now + 8
        speeds, imu = streams_from_mock(replay.feed("motion", start, 240))
        reversed_accel = IMUStream(replace(s, longitudinal_accel_mps2=-s.longitudinal_accel_mps2) for s in imu)
        report = replay.agent.run_passive(start, start + 12, speeds, reversed_accel)
        for name in ("brake_switch", "throttle"):
            self.assertIn("mean longitudinal acceleration", report.flagged[name].reasons[0])

    def test_idle_rpm_jitter_alone_cannot_validate_a_confirmed_sweep(self):
        replay = Replay({"neutral_rpm": "neutral_idle"})
        report = replay.stationary()
        self.assertIn("below 100 rpm", report.flagged["neutral_rpm"].reasons[0])


if __name__ == "__main__":
    unittest.main()
