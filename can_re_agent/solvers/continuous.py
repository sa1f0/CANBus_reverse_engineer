"""Fit timestamped physical measurements to candidate CAN integer fields."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from can_re_agent.hygiene.baseline import MessageBaseline, MessageKey
from can_re_agent.ingestion.can_listener import CanFrame


class Timestamped(Protocol):
    @property
    def timestamp(self) -> float: ...


@dataclass(frozen=True, slots=True)
class ContinuousCandidate:
    message_key: MessageKey
    start_bit: int
    bit_length: int
    byte_order: str
    is_signed: bool
    scale: float
    offset: float
    r_squared: float
    lag_ms: int
    normalized_variation: float
    score: float
    static_lsb: bool = False


@dataclass
class _LagGrid:
    lags: np.ndarray
    means: np.ndarray
    centered: np.ndarray
    unit_vectors: np.ndarray
    variation: np.ndarray


def _variation(values: np.ndarray) -> float:
    """Range-normalized total travel with extra weight for isolated jumps."""
    steps = np.abs(np.diff(values))
    total = steps.sum(dtype=float)
    # A wrap can inflate both total travel and the range. Compare travel to
    # travel capped at three typical moving increments to retain that evidence.
    cap = 3 * np.median(steps[steps > 0])
    return float((total / np.ptp(values)) * (total / np.minimum(steps, cap).sum()))


def _align(times, sensor_times, sensor_values, lags):
    """Use the same CAN observations at every lag, without extrapolating."""
    queries = times[None, :] + lags[:, None] / 1000
    covered = (queries.min(axis=0) >= sensor_times[0]) & (queries.max(axis=0) <= sensor_times[-1])
    # Do not turn a sensor dropout into a synthetic ramp.
    right = np.searchsorted(sensor_times, queries).clip(1, len(sensor_times) - 1)
    gaps = sensor_times[right] - sensor_times[right - 1]
    observed = (queries == sensor_times[right]) | (queries == sensor_times[right - 1])
    covered &= ((gaps <= 3 * np.median(np.diff(sensor_times))) | observed).all(axis=0)
    if covered.sum() < 8:
        return covered, None
    y = np.interp(queries[:, covered], sensor_times, sensor_values)
    changing = np.ptp(y, axis=1) > 0
    if not changing.any():
        return covered, None
    y = y[changing]
    means = y.mean(axis=1)
    centered = y - means[:, None]
    unit = centered / np.linalg.norm(centered, axis=1)[:, None]
    variation = np.array([_variation(row) for row in y])
    return covered, _LagGrid(lags[changing], means, centered, unit, variation)


def _fit(raw, grid, min_r_squared):
    """Peak squared Pearson correlation and centered OLS at that peak."""
    if len(np.unique(raw)) < 4:
        return None
    mean = raw.mean()
    centered = raw - mean
    energy = np.dot(centered, centered)
    correlations = np.einsum("ij,j->i", grid.unit_vectors, centered)
    r2 = np.minimum(correlations ** 2 / energy, 1.0)
    # Lags are ordered by magnitude. Prefer zero for indistinguishable peaks.
    peak = np.flatnonzero(r2 >= r2.max() - 1e-12)[0]
    if r2[peak] < min_r_squared:
        return None
    scale = np.dot(centered, grid.centered[peak]) / energy
    offset = grid.means[peak] - scale * mean
    variation = _variation(raw)
    # Penalize excess travel relative to the measured sweep, allowing 2% for quantization.
    score = r2[peak] * min(1.0, 1.02 * grid.variation[peak] / variation)
    return float(scale), float(offset), float(r2[peak]), int(grid.lags[peak]), float(variation), float(score)


def _scan(key, payloads, excluded, grid, max_bits, min_r_squared):
    for order in ("little", "big"):
        bits = np.unpackbits(payloads, axis=1, bitorder=order)
        varying = np.ptp(bits, axis=0).astype(bool)
        blocked = np.unpackbits(np.frombuffer(excluded, dtype=np.uint8), bitorder=order)
        for start in range(bits.shape[1]):
            raw = np.zeros(len(payloads), dtype=np.int64)
            for width in range(1, min(max_bits, bits.shape[1] - start) + 1):
                position = start + width - 1
                if blocked[position]:
                    break
                bit = bits[:, position].astype(np.int64)
                if order == "little":
                    raw |= bit << (width - 1)
                else:
                    raw = (raw << 1) | bit
                if width >= 8 and (not varying[start:start + 8].any() or not varying[position - 7:position + 1].any()):
                    continue
                if width < 2 or raw.min() == raw.max():
                    continue
                signed = np.where(raw >= 1 << (width - 1), raw - (1 << width), raw)
                start_bit = start if order == "little" else start ^ 7
                for is_signed, values in ((False, raw), (True, signed)):
                    fit = _fit(values, grid, min_r_squared)
                    if fit is not None:
                        lsb = start if order == "little" else position
                        yield ContinuousCandidate(key, start_bit, width, order + "_endian", is_signed,
                                                  *fit, static_lsb=not varying[lsb])


def _rank(candidate: ContinuousCandidate):
    first = candidate.start_bit % 8
    aligned = first == (0 if candidate.byte_order == "little_endian" else 7)
    conventional = aligned and candidate.bit_length in (8, 16, 32)
    key = candidate.message_key
    return (-round(candidate.score, 5), candidate.static_lsb, -round(candidate.r_squared, 10), not conventional,
            candidate.bit_length not in (8, 12, 16, 32), candidate.bit_length, candidate.is_signed,
            abs(candidate.lag_ms), key.arbitration_id, key.is_extended_id, key.dlc, key.is_fd,
            candidate.start_bit, candidate.byte_order)


def match_continuous(
    frames: Iterable[CanFrame],
    baselines: Mapping[MessageKey, MessageBaseline],
    ground_truth: Iterable[Timestamped],
    channel: str = "speed_mps",
    *,
    max_bits: int = 32,
    min_r_squared: float = 0.5,
) -> list[ContinuousCandidate]:
    """Scan a caller-selected sweep. Select a numeric sensor attribute with channel.

    Accepts SpeedStream, IMUStream or other timestamped measurements. Positive
    lag means the sensor reports after CAN. Each field is evaluated at 10 ms
    intervals from -300 to +300 ms. DBC start bits identify the Intel LSB or
    Motorola MSB. Observational ties retain alternatives, preferring aligned
    standard widths, shorter fields and unsigned representations.
    """
    if not isinstance(max_bits, int) or not 2 <= max_bits <= 32:
        raise ValueError("max_bits must be an integer from 2 to 32")
    if not 0 <= min_r_squared <= 1:
        raise ValueError("min_r_squared must be between 0 and 1")
    # For repeated acquisition timestamps the last reading supersedes earlier ones.
    readings = {s.timestamp: float(getattr(s, channel)) for s in ground_truth}
    if not all(np.isfinite(t) and np.isfinite(v) for t, v in readings.items()):
        raise ValueError("ground-truth timestamps and values must be finite")
    if len(readings) < 8:
        return []
    sensor_times, sensor_values = np.array(sorted(readings.items())).T
    groups = defaultdict(list)
    for frame in frames:
        if frame.is_error_frame or frame.is_remote_frame or not frame.dlc:
            continue
        if frame.dlc != len(frame.data) or not np.isfinite(frame.timestamp):
            raise ValueError("invalid CAN payload length or timestamp")
        key = MessageKey(frame.arbitration_id, frame.is_extended_id, frame.dlc, frame.is_fd)
        groups[key].append(frame)

    lags = np.array(sorted(range(-300, 301, 10), key=abs))
    matches = []
    for key, group in groups.items():
        group.sort(key=lambda frame: frame.timestamp)
        times = np.array([frame.timestamp for frame in group])
        covered, grid = _align(times, sensor_times, sensor_values, lags)
        if grid is None:
            continue
        payloads = np.frombuffer(b"".join(f.data for f in group), dtype=np.uint8).reshape(-1, key.dlc)
        excluded = baselines[key].exclusion_mask if key in baselines else bytes(key.dlc)
        matches.extend(_scan(key, payloads[covered], excluded, grid, max_bits, min_r_squared))
    return sorted(matches, key=_rank)
