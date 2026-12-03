"""Shared reference CSV format for live acquisition and virtual vehicles."""

import csv
import math
from contextlib import contextmanager
from dataclasses import astuple, dataclass, fields


@dataclass(frozen=True)
class ReferenceSample:
    timestamp: float
    speed_mps: float
    longitudinal_accel_mps2: float
    yaw_rate_deg_s: float
    engine_rpm: float | None = None
    throttle_pct: float | None = None
    steering_angle_deg: float | None = None


FULL_HEADER = [f.name for f in fields(ReferenceSample)]
REFERENCE_HEADER = FULL_HEADER[:4]


def _header(stream):
    header = next(csv.reader([stream.readline()]))
    if header not in (REFERENCE_HEADER, FULL_HEADER):
        raise ValueError("reference CSV header must be " + ",".join(REFERENCE_HEADER)
                         + " optionally followed by ," + ",".join(FULL_HEADER[4:]))
    return header


@contextmanager
def open_reference(path):
    if path is None:
        yield None, len(REFERENCE_HEADER)
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield stream, len(_header(stream))


def read_samples(stream, columns, now, since):
    """Tail complete, due records and leave a partial or future line queued."""
    while stream is not None:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(position)
            return
        if not line.strip():
            continue
        values = tuple(map(float, next(csv.reader([line]))))
        if len(values) != columns or not all(map(math.isfinite, values)):
            raise ValueError(f"expected {columns} finite numbers in reference CSV row")
        sample = ReferenceSample(*values)
        if sample.timestamp > now:
            stream.seek(position)
            return
        if sample.timestamp >= since:
            yield sample


@contextmanager
def reference_writer(path, *, require_full=False):
    if path is None:
        yield None
        return
    with path.open("a+", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell():
            # Never join a new reading onto a truncated row from an interrupted run.
            with path.open("rb") as tail:
                tail.seek(-1, 2)
                if tail.read(1) != b"\n":
                    raise ValueError("reference CSV ends with an incomplete line")
            stream.seek(0)
            header = _header(stream)
            if require_full and header != FULL_HEADER:
                raise ValueError("use a fresh reference CSV path to record RPM, throttle and steering")
            stream.seek(0, 2)
        else:
            header = FULL_HEADER
            writer.writerow(header)
            stream.flush()

        def append(sample):
            writer.writerow(astuple(sample)[:len(header)])
            stream.flush()

        yield append
