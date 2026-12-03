"""Receive-only guided discovery and passive verification on a shared capture clock."""

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from enum import Enum

import numpy as np

from can_re_agent.config import DISCRETE_LOOKBACK_S, DISCRETE_SETTLE_S
from can_re_agent.hygiene.baseline import MessageKey, profile_idle
from can_re_agent.ingestion.can_listener import CanFrame, CanListener
from can_re_agent.sensors.ground_truth import DbcPrior, IMUStream, SpeedStream, UserPromptAdapter
from can_re_agent.solvers.continuous import Timestamped, match_continuous
from can_re_agent.solvers.discrete import SignatureType as Sig, match_discrete


class Mode(str, Enum):
    IDLE = "idle"
    STATIONARY = "stationary_guided"
    PASSIVE = "passive_motion"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class SignalField:
    message_key: MessageKey
    start_bit: int
    bit_length: int
    byte_order: str
    is_signed: bool
    scale: float
    offset: float
    score: float
    lag_ms: int = 0

    @property
    def layout(self):
        return self.message_key, self.start_bit, self.bit_length, self.byte_order, self.is_signed

    def mask(self) -> int:
        bits = (1 << self.bit_length) - 1
        if self.byte_order == "little_endian":
            return bits << self.start_bit
        size = self.message_key.dlc
        shift = size * 8 - (self.start_bit ^ 7) - self.bit_length
        return int.from_bytes((bits << shift).to_bytes(size, "big"), "little")

    def overlaps(self, other: "SignalField") -> bool:
        return self.message_key == other.message_key and bool(self.mask() & other.mask())

    def series(self, frames: Iterable[CanFrame]):
        key = self.message_key
        little = self.byte_order == "little_endian"
        shift = self.start_bit if little else key.dlc * 8 - (self.start_bit ^ 7) - self.bit_length
        samples = []
        for f in frames:
            if f.is_remote_frame or f.is_error_frame or MessageKey(
                f.arbitration_id, f.is_extended_id, f.dlc, f.is_fd
            ) != key:
                continue
            raw = (int.from_bytes(f.data, "little" if little else "big") >> shift) % (1 << self.bit_length)
            if self.is_signed and raw >= 1 << (self.bit_length - 1):
                raw -= 1 << self.bit_length
            samples.append((f.timestamp, raw * self.scale + self.offset))
        return np.array(sorted(samples), dtype=float).reshape(-1, 2).T


@dataclass(frozen=True, slots=True)
class Finding:
    name: str
    unit: str
    candidate: SignalField | None
    reasons: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Attempt:
    action: str
    confirmation_time: float | None
    reason: str
    alternatives: tuple[SignalField, ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    mode: Mode
    high_confidence: dict[str, Finding]
    flagged: dict[str, Finding]
    attempts: tuple[Attempt, ...]


@dataclass(frozen=True, slots=True)
class Trial:
    name: str
    instruction: str
    signatures: tuple[Sig, ...] = ()
    channel: str = ""
    unit: str = ""
    requires: str = ""


GUIDED = (
    Trial("door_open", "Open one closed door, hold it open, then close it.", (Sig.STEP_AND_HOLD,)),
    Trial("lock", "With doors closed, activate lock once.", (Sig.BRIEF_PULSE,)),
    Trial("unlock", "Activate unlock once.", (Sig.BRIEF_PULSE,)),
    Trial("left_blinker", "Operate only the LEFT indicator for three cycles, then turn it off.",
          (Sig.PERIODIC_TOGGLE, Sig.STEP_AND_HOLD)),
    Trial("right_blinker", "Operate only the RIGHT indicator for three cycles, then turn it off.",
          (Sig.PERIODIC_TOGGLE, Sig.STEP_AND_HOLD)),
    Trial("brake_switch", "Press and hold the brake, then release.", (Sig.STEP_AND_HOLD,)),
    Trial("gear_selector", "With the vehicle secured and brake held, select the permitted gear states, "
          "pausing at each and finishing in neutral.", (Sig.STEP_AND_HOLD,), requires="brake_switch"),
    Trial("neutral_rpm", "While stationary in neutral, vary engine RPM and return to idle.",
          channel="engine_rpm", unit="rpm", requires="gear_selector"),
    Trial("steering", "While stationary, sweep steering in both directions and return to center.",
          channel="steering_angle_deg", unit="deg"),
)


def _wait_until(timestamp: float):
    time.sleep(max(0.0, timestamp - time.time()))


def _fit_fields(frames, baseline, references, channel, occupied=()):
    readings = [s for s in references if getattr(s, channel, None) is not None]
    matches = match_continuous(frames, baseline, readings, channel, min_r_squared=0.95)
    fields = []
    for m in matches:
        f = SignalField(m.message_key, m.start_bit, m.bit_length, m.byte_order, m.is_signed,
                        m.scale, m.offset, m.score, m.lag_ms)
        if f.score < 0.94 or any(f.overlaps(other) for other in occupied):
            continue
        if fields and f.score < fields[0].score - 0.005:
            break
        # Nested packing variants of a single correlated range are one hypothesis
        # here. Phase 5's conventional-width tie break supplies the representative.
        if not any(f.overlaps(other) for other in fields):
            fields.append(f)
    return fields


def _switch_fields(trial, frames, baseline, event, previous=()):
    fields = []
    matches = [m for m in match_discrete(frames, baseline, event)
               if m.signature_type in trial.signatures
               and (m.bit_length > 1) == (trial.name == "gear_selector")]
    if previous:
        original = {(p.message_key, p.start_bit, p.bit_length) for p in previous}
        matches = [m for m in matches if (m.message_key, m.start_bit, m.bit_length) in original]

    def quiet_at_idle(match):
        profile = baseline.get(match.message_key)
        if profile is None:
            return True
        mask = ((1 << match.bit_length) - 1) << match.start_bit
        static = int.from_bytes(bytes(b.static_mask for b in profile.bytes), "little")
        return static & mask == mask

    matches = [m for m in matches if quiet_at_idle(m)]
    if any(m.signature_type == Sig.PERIODIC_TOGGLE for m in matches):
        matches = [m for m in matches if m.signature_type == Sig.PERIODIC_TOGGLE]
    if any(m.returned_to_baseline for m in matches):
        matches = [m for m in matches if m.returned_to_baseline or m.signature_type == Sig.PERIODIC_TOGGLE]
    for m in matches:
        gear = trial.name == "gear_selector"
        f = SignalField(m.message_key, m.start_bit, m.bit_length, "little_endian", False, 1, 0, m.confidence)
        t, values = f.series(frames)
        if gear:
            active = values[(t >= event.prompted_at) & (t <= event.confirmed_at)]
            settled = values[t > event.confirmed_at]
            if len(np.unique(active)) < 3 or len(np.unique(settled)) > 1:
                continue
        if not gear and len(values[t < event.prompted_at]) and values[t < event.prompted_at][-1] == 1:
            f = replace(f, scale=-1, offset=1)
        # On a retry, retain every reproduced location that passed the signature
        # checks. A small timing advantage cannot disambiguate repeated bits.
        if not previous and fields and f.score < fields[0].score - 0.05:
            break
        if not any(f.overlaps(other) for other in fields):
            fields.append(f)
    return fields


def _aligned(times, readings, channel):
    """Interpolate within sensor coverage, leaving gaps over three periods missing."""
    samples = sorted({s.timestamp: getattr(s, channel) for s in readings}.items())
    if len(samples) < 2:
        return np.full(len(times), np.nan)
    t, values = np.asarray(samples).T
    right = np.searchsorted(t, times).clip(1, len(t) - 1)
    y = np.interp(times, t, values, left=np.nan, right=np.nan)
    gap = t[right] - t[right - 1] > 3 * np.median(np.diff(t))
    y[gap & (t[right] != times) & (t[right - 1] != times)] = np.nan
    return y


class Orchestrator:
    """One session. Idle and motion bounds use the listener's acquisition clock.

    The caller starts background capture and supplies a current stationary check.
    reference_window(start, end) returns independent, timestamped measurements
    with engine_rpm, optional throttle_pct, and/or steering_angle_deg attributes.
    A replay may inject a no-op wait_until once its capture is available.
    """

    def __init__(self, listener: CanListener, *, prior: DbcPrior | None = None,
                 wait_until: Callable[[float], None] = _wait_until):
        self.listener = listener
        self.prior = prior
        self.wait_until = wait_until
        self.mode = Mode.IDLE
        self.baseline = {}
        self._findings: dict[str, Finding] = {}
        self._attempts: list[Attempt] = []
        self._blinker_windows = {}
        self._pedal_options: list[SignalField] = []
        self._guided_end = -math.inf
        self._neutral_value = None

    def _prior_conflicts(self, finding):
        f = finding.candidate
        if self.prior is None or f is None:
            return ()
        normalize = lambda name: "".join(c for c in name.casefold() if c.isalnum())
        aliases = {normalize(finding.name)}
        aliases.update({"speed": {"vehiclespeed"}, "neutral_rpm": {"rpm", "enginerpm"},
                        "steering": {"steeringangle"}, "throttle": {"throttleposition"}}.get(finding.name, ()))
        conflicts = []
        for msg in self.prior.database.messages:
            for sig in msg.signals:
                if normalize(sig.name) not in aliases:
                    continue
                expected = MessageKey(msg.frame_id, msg.is_extended_frame, msg.length, msg.is_fd)
                for label, actual, prior in (
                    ("message_key", f.message_key, expected), ("start_bit", f.start_bit, sig.start),
                    ("bit_length", f.bit_length, sig.length), ("byte_order", f.byte_order, sig.byte_order),
                    ("is_signed", f.is_signed, sig.is_signed), ("scale", f.scale, sig.scale),
                    ("offset", f.offset, sig.offset),
                ):
                    tolerance = abs(f.scale) * 0.1 if label == "offset" else 1e-8
                    equal = (math.isclose(actual, prior, rel_tol=0.005, abs_tol=tolerance)
                             if label in ("scale", "offset") else actual == prior)
                    if not equal:
                        conflicts.append(f"DBC prior {msg.name}.{sig.name} {label}: observed {actual}, prior {prior}")
                if finding.unit and sig.unit and normalize(finding.unit) != normalize(sig.unit):
                    conflicts.append(f"DBC prior {msg.name}.{sig.name} unit: observed {finding.unit}, prior {sig.unit}")
        return tuple(conflicts)

    def report(self) -> DiscoveryReport:
        high, flagged = {}, {}
        for name, finding in self._findings.items():
            reasons = finding.reasons + self._prior_conflicts(finding)
            if self.mode != Mode.COMPLETE and name in ("steering", "brake_switch", "throttle"):
                reasons += ("Awaiting passive motion verification",)
            result = replace(finding, reasons=reasons)
            (flagged if reasons or finding.candidate is None else high)[name] = result
        return DiscoveryReport(self.mode, high, flagged, tuple(self._attempts))

    def run_stationary(self, idle_start: float, idle_end: float, prompts: UserPromptAdapter, *,
                       stationary: Callable[[], bool],
                       reference_window: Callable[[float, float], Iterable[Timestamped]] = lambda a, b: ()):
        if self.mode != Mode.IDLE or not stationary():
            raise RuntimeError("start the guided session while stationary and in IDLE mode")
        self.wait_until(idle_end)
        idle = self.listener.slice(idle_start, idle_end)
        self.baseline = profile_idle(idle)
        if not stationary() or not any(b.sample_count >= 2 for b in self.baseline.values()):
            raise ValueError("a stationary idle baseline with repeated data frames is required")
        self.mode = Mode.STATIONARY
        self._guided_end = idle_end
        for trial in GUIDED:
            if trial.requires and self._findings[trial.requires].reasons:
                self._findings[trial.name] = Finding(trial.name, trial.unit, None,
                                                    (f"Unresolved prerequisite: {trial.requires}",))
                continue
            self._guided_trial(trial, prompts, stationary, reference_window)
            if trial.name == "right_blinker" and not self._verify_blinkers() and len(self._blinker_windows) == 2:
                self._blinker_windows.clear()
                for side in (t for t in GUIDED if t.name.endswith("blinker")):
                    instruction = "Side isolation failed. Start with both indicators off. " + side.instruction
                    self._guided_trial(replace(side, instruction=instruction), prompts, stationary, reference_window)
                self._verify_blinkers()
        if "throttle" not in self._findings:
            self._findings["throttle"] = Finding("throttle", "%", None, ("No independent throttle reference",))
        self.mode = Mode.PASSIVE
        return self.report()

    def _guided_trial(self, trial, prompts, stationary, reference_window):
        previous = []
        reason = ""
        fields = []
        for attempt in range(2):
            if not stationary():
                reason = "Vehicle is moving; stationary trial unavailable"
                break
            instruction = trial.instruction
            if attempt:
                instruction = f"{reason}. Reset the starting state. Repeat only this action. {instruction}"
                if previous and trial.signatures == (Sig.STEP_AND_HOLD,) and trial.name != "gear_selector":
                    instruction += " Vary the hold duration and return the control to its starting state."
            event = prompts.confirm(trial.name, instruction)
            if event is None:
                reason = "User did not confirm this trial"
                break
            if event.action != trial.name or not self._guided_end <= event.prompted_at <= event.confirmed_at:
                raise ValueError("confirmation must belong to the current trial and capture window")
            end = event.confirmed_at + DISCRETE_SETTLE_S
            self.wait_until(end)
            self._guided_end = end
            if not stationary():
                reason = "Vehicle moved during the stationary trial"
                break
            frames = self.listener.slice(event.prompted_at - DISCRETE_LOOKBACK_S, end)
            refs = []
            sweep_issue = ""
            if trial.channel:
                frames = tuple(f for f in frames if f.timestamp >= event.prompted_at)
                refs = list(reference_window(event.prompted_at, end))
                readings = [getattr(s, trial.channel) for s in refs if event.prompted_at <= s.timestamp
                            <= event.confirmed_at and getattr(s, trial.channel, None) is not None]
                if len(readings) < 8:
                    sweep_issue = f"Fewer than eight independent {trial.channel} readings during the action"
                elif trial.name == "neutral_rpm":
                    _, gears = self._findings["gear_selector"].candidate.series(frames)
                    if not len(gears) or not np.all(gears == self._neutral_value):
                        sweep_issue = "Selector did not stay in the confirmed neutral state"
                    elif np.ptp(readings) < 100:
                        sweep_issue = "Confirmed RPM excursion below 100 rpm"
                elif min(readings) >= -3 or max(readings) <= 3:
                    sweep_issue = "Steering reference did not sweep beyond 3 degrees on both sides of zero"
                fields = [] if sweep_issue else _fit_fields(frames, self.baseline, refs, trial.channel)
            else:
                fields = _switch_fields(trial, frames, self.baseline, event, previous)
            # A missed action has no candidate evidence. Intersect every nonempty attempt.
            if previous:
                if trial.channel:
                    previous_layouts = {p.layout for p in previous}
                    fields = [f for f in fields if f.layout in previous_layouts]
                if not fields:
                    sweep_issue = "Retry did not reproduce any of the original candidate fields"
            if not fields:
                signatures = " or ".join(signature.value for signature in trial.signatures)
                reason = sweep_issue or (f"No corroborated sweep against {trial.channel}" if trial.channel else
                                         f"No expected {signatures} transition after the prompt")
            elif len(fields) > 1:
                locations = ", ".join(f"{f.message_key.arbitration_id:#x}/bit {f.start_bit}" for f in fields)
                reason = f"Confounded {trial.name} candidates at {locations}"
            elif not trial.channel and fields[0].score < 0.75:
                reason = f"{trial.name} transition confidence {fields[0].score:.3f} below 0.75"
            else:
                reason = ""
                if trial.name == "gear_selector":
                    times, gears = fields[0].series(frames)
                    self._neutral_value = gears[times <= event.confirmed_at][-1]
                if trial.name.endswith("blinker"):
                    self._blinker_windows[trial.name] = tuple(f for f in frames if f.timestamp >= event.prompted_at)
                if trial.name == "neutral_rpm":
                    pedals = _fit_fields(frames, self.baseline, refs, "throttle_pct", occupied=fields)
                    self._pedal_options = pedals
                    if len(pedals) == 1:
                        self._findings["throttle"] = Finding("throttle", "%", pedals[0])
                    elif pedals:
                        self._findings["throttle"] = Finding("throttle", "%", pedals[0],
                                                             ("Confounded throttle reference candidates",))
                    elif any(getattr(s, "throttle_pct", None) is not None for s in refs):
                        self._findings["throttle"] = Finding("throttle", "%", None,
                                                             ("No separate field matched the pedal reference",))
            self._attempts.append(Attempt(trial.name, event.confirmed_at, reason, tuple(fields)))
            if not reason:
                break
            previous = fields
        self._findings[trial.name] = Finding(trial.name, trial.unit, fields[0] if fields else None,
                                            (reason,) if reason else ())

    def _verify_blinkers(self):
        names = ("left_blinker", "right_blinker")
        issues = [f"Missing isolated {name} trial" for name in names if name not in self._blinker_windows]
        for name, opposite in zip(names, reversed(names)):
            f = self._findings[name].candidate
            if f and opposite in self._blinker_windows:
                _, values = f.series(self._blinker_windows[opposite])
                if len(values) < 3 or np.any(values != 0):
                    issues.append(f"{name} isolation failed during {opposite}: "
                                  f"{np.count_nonzero(values)} active out of {len(values)} samples")
        for name in names:
            item = self._findings[name]
            if not issues:
                self._findings[name] = replace(item, evidence=("Inactive throughout opposite indicator trial",))
            else:
                self._findings[name] = replace(item, reasons=item.reasons + tuple(issues))
        if issues:
            self._attempts.append(Attempt("blinker_cross_check", None, ". ".join(issues)))
        return not issues

    def run_passive(self, start: float, end: float, speed: SpeedStream, imu: IMUStream) -> DiscoveryReport:
        """Analyze one finite driving window. This mode accepts sensor streams only."""
        if self.mode != Mode.PASSIVE or not self._guided_end <= start < end:
            raise ValueError("a subsequent motion window is required after stationary discovery")
        self.wait_until(end)
        frames = self.listener.slice(start, end)
        speeds, inertial = list(speed), list(imu)
        occupied = [v.candidate for v in self._findings.values() if v.candidate and not v.reasons]
        candidates = _fit_fields(frames, self.baseline, speeds, "speed_mps", occupied)
        in_window = [s.speed_mps for s in speeds if start <= s.timestamp < end]
        reason = ()
        if len(in_window) < 8 or np.ptp(in_window) < 0.5:
            reason = ("Insufficient motion speed sweep (need eight samples and 0.5 m/s variation)",)
        elif not candidates:
            reason = ("No speed candidate met the correlation and smoothness cutoffs",)
        elif len(candidates) > 1:
            locations = ", ".join(f"{f.message_key.arbitration_id:#x}/bit {f.start_bit}" for f in candidates)
            reason = (f"Confounded speed calibration at {locations}",)
        self._findings["speed"] = Finding("speed", "m/s", candidates[0] if candidates else None, reason,
                                         ("OLS against speed reference; packing ties use Phase 5 ranking",))
        for name in ("steering", "brake_switch", "throttle"):
            item = self._findings[name]
            alternatives = self._pedal_options if name == "throttle" else [item.candidate]
            if item.candidate is None or (item.reasons and len(alternatives) < 2):
                continue
            checks = [(f, *_motion_check(name, f, frames, speeds, inertial)) for f in alternatives]
            verified = [(f, detail) for f, ok, detail in checks if ok]
            if len(verified) == 1:
                f, detail = verified[0]
                self._findings[name] = replace(item, candidate=f, reasons=(), evidence=item.evidence + (detail,))
            elif verified:
                self._findings[name] = replace(item, reasons=(f"{len(verified)} {name} fields also fit motion",))
            else:
                self._findings[name] = replace(item, reasons=tuple(detail for _, _, detail in checks))
        self.mode = Mode.COMPLETE
        return self.report()


def _motion_check(name, candidate, frames, speeds, inertial):
    t, x = candidate.series(frames)
    channel = "yaw_rate_deg_s" if name == "steering" else "longitudinal_accel_mps2"
    y = _aligned(t, inertial, channel)
    moving = (_aligned(t, speeds, "speed_mps") > 0.5) & np.isfinite(y)
    x, y = x[moving], y[moving]
    if name == "steering":
        if len(x) < 8 or not (x.min() < 0 < x.max() and y.min() < 0 < y.max()):
            return False, f"steering polarity needs both turn directions in eight moving samples; got {len(x)} samples"
        corr = float(np.corrcoef(x, y)[0, 1])
        return corr >= 0.75, f"steering polarity: yaw correlation {corr:.3f}, require >= 0.75"
    active = x > (0.5 if name == "brake_switch" else 5)
    detail = f"{name}: {active.sum()} active and {(~active).sum()} inactive moving samples"
    if active.sum() < 3 or (~active).sum() < 3:
        return False, detail + ", need at least three of each"
    direction = -1 if name == "brake_switch" else 1
    on, off = y[active].mean(), y[~active].mean()
    ok = direction * on > 0.3 and direction * (on - off) > 0.3
    return ok, detail + f", mean longitudinal acceleration {on:.2f}/{off:.2f} m/s² (active/inactive)"
