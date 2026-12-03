"""Rank discrete CAN fields around a guided action. Bit zero is byte zero's LSB."""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from statistics import median

from can_re_agent.config import (
    DISCRETE_LOOKBACK_S,
    DISCRETE_MAX_FIELD_BITS,
    DISCRETE_MIN_HOLD_S,
    DISCRETE_SETTLE_S,
)
from can_re_agent.hygiene.baseline import Classification, MessageBaseline, MessageKey
from can_re_agent.ingestion.can_listener import CanFrame
from can_re_agent.sensors.ground_truth import UserConfirmation


class SignatureType(str, Enum):
    STEP_AND_HOLD = "STEP_AND_HOLD"
    BRIEF_PULSE = "BRIEF_PULSE"
    PERIODIC_TOGGLE = "PERIODIC_TOGGLE"


@dataclass(frozen=True, slots=True)
class CandidateMatch:
    message_key: MessageKey
    start_bit: int
    bit_length: int
    signature_type: SignatureType
    confidence: float

    returned_to_baseline: bool = False

    @property
    def arbitration_id(self) -> int:
        return self.message_key.arbitration_id


@dataclass(frozen=True, slots=True)
class _Run:
    value: int
    first: float
    last: float
    count: int

    @property
    def duration(self) -> float:
        return self.last - self.first


def _runs(times: list[float], words: list[int], start: int, mask: int) -> list[_Run]:
    values = [(word >> start) & mask for word in words]
    boundaries = [0]
    boundaries.extend(i for i in range(1, len(values)) if values[i] != values[i - 1])
    boundaries.append(len(values))
    return [
        _Run(values[a], times[a], times[b - 1], b - a)
        for a, b in zip(boundaries, boundaries[1:])
    ]


def _periodic_quality(runs: list[_Run], index: int, cadence: float) -> float:
    # Five edges prove two complete cycles. Two isolated lock pulses have four.
    edges = runs[index:index + 5]
    if len(edges) < 5:
        return 0.0
    periods = [b.first - a.first for a, b in zip(edges, edges[2:])]
    period = median(periods)
    if not 1 / 3.1 <= period <= 1 / 0.48:
        return 0.0
    counts = [run.count for run in edges[:-1]]
    if min(counts) < 2:
        # A cyclic sender can report one frame per half-cycle. Require every
        # observed edge interval to match the sender's established cadence.
        if max(counts) != 1 or any(
            abs(b.first - a.first - cadence) > 0.2 * cadence for a, b in zip(edges, edges[1:])
        ):
            return 0.0
    error = (max(periods) - min(periods)) / period
    return 1 - error if error <= 0.20 else 0.0


def _best_signature(
    runs: list[_Run], width: int, confirmation: UserConfirmation, min_hold_s: float, cadence: float
) -> tuple[SignatureType, float, bool] | None:
    # Keep the pre-prompt reference while transient switch readings settle.
    # Preserve pulse trains that already exhibit a periodic signature.
    onset = next((i for i in range(1, len(runs)) if runs[i].first >= confirmation.prompted_at), None)
    corrected_onset = None
    if onset is not None and not (width == 1 and _periodic_quality(runs, onset, cadence)):
        for i in range(onset, len(runs)):
            active = runs[i]
            if active.first > confirmation.confirmed_at + cadence:
                break
            if active.duration >= min_hold_s:
                if (i > onset and active.last >= confirmation.confirmed_at
                        and active.value != runs[onset - 1].value):
                    corrected_onset = i
                break
    # A joint transition between settled values supports treating neighboring bits
    # as one field. Three observed plateaus provide stronger width evidence.
    stable_values = {run.value for run in runs if run.duration >= min_hold_s}
    joint_transition = False
    if width > 1:
        ends = 1 | (1 << (width - 1))
        joint_transition = any(
            (a.value ^ b.value) & ends == ends
            and min(a.duration, b.duration) >= min_hold_s
            for a, b in zip(runs, runs[1:])
        )
        # Gray-coded states can change one bit at a time. Report a weaker
        # boundary hypothesis when three or more sustained plateaus support it.
        if not joint_transition and (len(stable_values) < 3 or
                                     any(run.duration < min_hold_s for run in runs)):
            return None

    best = None
    for i in range(1, len(runs)):
        if corrected_onset is not None and onset <= i < corrected_onset:
            continue
        before, active = runs[i - 1], runs[i]
        if i == corrected_onset:
            before = runs[onset - 1]
        # The first changed sample can arrive one message period after confirmation.
        if not confirmation.prompted_at <= active.first <= confirmation.confirmed_at + cadence:
            continue
        if before.count < 2 or before.first > confirmation.prompted_at:
            continue
        periodic = _periodic_quality(runs, i, cadence) if width == 1 else 0.0
        following = runs[i + 1] if i + 1 < len(runs) else None
        if periodic:
            kind = SignatureType.PERIODIC_TOGGLE
            strength = 0.73 + 0.10 * periodic
        elif (width == 1 and following and following.value == before.value
              and following.count >= 2 and 0 < following.first - active.first < 0.5):
            kind = SignatureType.BRIEF_PULSE
            strength = 0.69 + 0.06 * min(active.count / 3, 1)
        elif active.duration >= min_hold_s:
            kind = SignatureType.STEP_AND_HOLD
            strength = 0.66 + 0.08 * min(active.duration / (2 * min_hold_s), 1)
            if width > 1:
                strength += 0.09 if joint_transition and len(stable_values) >= 3 else -0.04
            elif i == 1 and len(runs) <= 3:
                # A clean switch can hold through confirmation and release once.
                hold_target = max(min_hold_s, confirmation.confirmed_at - active.first)
                strength += 0.09 * min(active.duration / hold_target, 1)
            settled = sum(run.count for run in runs if run.duration >= min_hold_s)
            strength *= 0.5 + 0.5 * settled / sum(run.count for run in runs)
        else:
            continue

        # Prefer a settled starting state and a transition near the guided cue.
        delay = active.first - confirmation.prompted_at
        score = strength + 0.10 * min(before.duration / min_hold_s, 1) + 0.07 / (1 + delay)
        returned = (width == 1 and kind == SignatureType.STEP_AND_HOLD
                    and following is runs[-1] and following.value == runs[0].value
                    and (i == 1 or i == corrected_onset) and following.duration >= min_hold_s)
        if returned:
            score = 0.94 + 0.05 / (1 + delay)
            if following.first > confirmation.confirmed_at + cadence:
                score -= 0.04
        if width == 1 and kind == SignatureType.STEP_AND_HOLD and not returned:
            # A periodic sender with an observed, settled return scores >= 0.90.
            score = min(0.89, score - 0.08)
        if kind == SignatureType.BRIEF_PULSE and (i != 1 or following is not runs[-1]):
            score -= 0.14
        if best is None or score > best[1]:
            best = (kind, score, returned)
    return best


def _match_segment(
    frames: list[CanFrame], key: MessageKey, excluded: int, confirmation: UserConfirmation,
    min_hold_s: float, cadence: float, max_field_bits: int,
) -> Iterator[CandidateMatch]:
    times = [frame.timestamp for frame in frames]
    words = [int.from_bytes(frame.data, "little") for frame in frames]
    varying = 0
    for word in words:
        varying |= word ^ words[0]
    available = varying & ~excluded
    for start in range(key.dlc * 8):
        for width in range(1, min(max_field_bits, key.dlc * 8 - start) + 1):
            mask = (1 << width) - 1
            if (available >> start) & mask != mask:
                break
            runs = _runs(times, words, start, mask)
            match = _best_signature(runs, width, confirmation, min_hold_s, cadence)
            if match:
                kind, score, returned = match
                yield CandidateMatch(key, start, width, kind, score, returned)


def _discrete_exclusions(baseline: MessageBaseline | None) -> int:
    if baseline is None:
        return 0
    excluded = int.from_bytes(baseline.exclusion_mask, "little")
    jitter = 0
    for field in baseline.fields:
        if field.classification == Classification.ANALOG_JITTER:
            jitter |= ((1 << field.bit_length) - 1) << field.start_bit
    # Adjacent analog-field hypotheses can cover idle-static switch bits.
    # Exclude only the bits actually observed varying inside those fields.
    for byte in baseline.bytes:
        varying = (0xFF ^ byte.static_mask) << (8 * byte.index)
        excluded |= varying & jitter
    return excluded


def _match_sparse(
    frames: list[CanFrame], key: MessageKey, baseline: MessageBaseline | None,
    excluded: int, confirmation: UserConfirmation, min_hold_s: float,
) -> Iterator[CandidateMatch]:
    """Use observed state updates when the ID has no established periodic cadence."""
    after = [frame for frame in frames if frame.timestamp >= confirmation.prompted_at]
    if not after:
        return
    prior = next((f for f in reversed(frames) if f.timestamp < confirmation.prompted_at), None)
    if prior is not None:
        reference = int.from_bytes(prior.data, "little")
    elif baseline is not None:
        reference = int.from_bytes(bytes(b.noise_floor.minimum for b in baseline.bytes), "little")
        excluded |= ~int.from_bytes(bytes(b.static_mask for b in baseline.bytes), "little")
    else:
        return
    times = [f.timestamp for f in after]
    words = [int.from_bytes(f.data, "little") for f in after]
    for bit in range(8 * key.dlc):
        if excluded & (1 << bit):
            continue
        initial = (reference >> bit) & 1
        changes = _runs(times, words, bit, 1)
        if changes[0].value == initial:
            changes = changes[1:]
        if not changes or changes[0].first > confirmation.confirmed_at:
            continue
        if len(changes) == 1:
            # Silence after a single edge leaves persistence unverified.
            kind = SignatureType.STEP_AND_HOLD
            score = 0.60 if changes[0].duration >= min_hold_s else 0.45
        elif len(changes) == 2:
            elapsed = changes[1].first - changes[0].first
            if 0 < elapsed < 0.5:
                kind, score = SignatureType.BRIEF_PULSE, 0.65
            elif elapsed >= min_hold_s:
                kind, score = SignatureType.STEP_AND_HOLD, 0.65
            else:
                continue
        else:
            continue
        returned = kind == SignatureType.STEP_AND_HOLD and len(changes) == 2
        yield CandidateMatch(key, bit, 1, kind, score, returned)


def match_discrete(
    frames: Iterable[CanFrame],
    baselines: Mapping[MessageKey, MessageBaseline],
    confirmation: UserConfirmation,
    *,
    lookback_s: float = DISCRETE_LOOKBACK_S,
    settle_s: float = DISCRETE_SETTLE_S,
    min_hold_s: float = DISCRETE_MIN_HOLD_S,
    max_field_bits: int = DISCRETE_MAX_FIELD_BITS,
) -> list[CandidateMatch]:
    """Rank contiguous LSB-first fields by observed shape and timing.

    Supply a capture covering [prompted_at - lookback_s, confirmed_at + settle_s).
    Lookback establishes the initial state. Onsets must fall between the prompt
    and confirmation (with one sample period of tolerance at the right edge).
    Longer settle windows can reveal slower blinkers and additional gear states.
    Confidence is a heuristic score from 0 to 1. Absent idle profiles contribute
    no exclusion bits. A matching signal on another ID can be equally plausible.
    Sparse state-change reports can yield tentative single-bit candidates using
    a pre-prompt reading or idle-static bit as reference.
    """
    if not all(math.isfinite(t) for t in (confirmation.prompted_at, confirmation.confirmed_at)):
        raise ValueError("confirmation timestamps must be finite")
    if confirmation.confirmed_at < confirmation.prompted_at:
        raise ValueError("confirmation precedes the prompt")
    if not all(math.isfinite(x) and x > 0 for x in (lookback_s, settle_s, min_hold_s)):
        raise ValueError("window durations must be positive and finite")
    if not isinstance(max_field_bits, int) or not 1 <= max_field_bits <= 64:
        raise ValueError("max_field_bits must be an integer from 1 to 64")

    groups = defaultdict(list)
    start = confirmation.prompted_at - lookback_s
    end = confirmation.confirmed_at + settle_s
    for frame in frames:
        if frame.is_error_frame or frame.is_remote_frame or not start <= frame.timestamp < end:
            continue
        if frame.dlc != len(frame.data):
            raise ValueError("frame DLC must match payload length")
        key = MessageKey(frame.arbitration_id, frame.is_extended_id, frame.dlc, frame.is_fd)
        groups[key].append(frame)

    candidates = {}
    for key, group in groups.items():
        group.sort(key=lambda frame: frame.timestamp)
        intervals = [b.timestamp - a.timestamp for a, b in zip(group, group[1:])]
        positive = [interval for interval in intervals if interval > 0]
        if not positive:
            continue
        baseline = baselines.get(key)
        regular_idle = (baseline is not None and baseline.sample_count >= 3
                        and baseline.median_period_s is not None and baseline.median_period_s > 0
                        and baseline.period_stddev_s is not None
                        and baseline.period_stddev_s <= 0.25 * baseline.median_period_s)
        cadence = baseline.median_period_s if regular_idle else median(positive)
        excluded = _discrete_exclusions(baseline)
        # A capture gap cannot prove a hold duration, pulse width or blink period.
        cuts = [0] + [i for i, gap in enumerate(intervals, 1) if gap > 3 * cadence] + [len(group)]
        if not regular_idle and all(b - a <= 3 for a, b in zip(cuts, cuts[1:])):
            for match in _match_sparse(group, key, baseline, excluded, confirmation, min_hold_s):
                candidates[key, match.start_bit, match.bit_length] = match
            continue
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 3:
                continue
            for match in _match_segment(group[a:b], key, excluded, confirmation, min_hold_s,
                                        cadence, max_field_bits):
                identity = key, match.start_bit, match.bit_length
                if identity not in candidates or candidates[identity].confidence < match.confidence:
                    candidates[identity] = match
    return sorted(candidates.values(), key=lambda m: (
        -m.confidence, m.arbitration_id, m.message_key.is_extended_id,
        m.message_key.dlc, m.message_key.is_fd, m.start_bit, m.bit_length,
    ))
