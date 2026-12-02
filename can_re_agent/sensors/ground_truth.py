"""Ground-truth adapters on the same seconds-based clock as captured CAN.

Live sources supply Unix timestamps. Replay sources preserve the capture clock,
and replay prompts can use that clock through the injectable clock function.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Literal, cast

from cantools.database import load_file
from cantools.database.can import Database

from can_re_agent.ingestion.mock_bus import MockSample


@dataclass(frozen=True, slots=True)
class SpeedSample:
    timestamp: float
    speed_mps: float


@dataclass(frozen=True, slots=True)
class IMUSample:
    timestamp: float
    longitudinal_accel_mps2: float
    yaw_rate_deg_s: float


class SpeedStream:
    """Iterate over timestamped speed samples from a replay or live source."""

    def __init__(self, source: Iterable[SpeedSample]) -> None:
        self._source = source

    def __iter__(self) -> Iterator[SpeedSample]:
        return iter(self._source)


class IMUStream:
    """Iterate over timestamped longitudinal acceleration and yaw rate."""

    def __init__(self, source: Iterable[IMUSample]) -> None:
        self._source = source

    def __iter__(self) -> Iterator[IMUSample]:
        return iter(self._source)


def streams_from_mock(samples: Iterable[MockSample]) -> tuple[SpeedStream, IMUStream]:
    """Build two repeatable streams from one finite mock run, preserving its clock."""
    speeds: list[SpeedSample] = []
    imu: list[IMUSample] = []
    for sample in samples:
        truth = sample.ground_truth
        speeds.append(SpeedSample(truth.timestamp, truth.speed_mps))
        imu.append(IMUSample(truth.timestamp, truth.longitudinal_accel_mps2, truth.yaw_rate_deg_s))
    return SpeedStream(speeds), IMUStream(imu)


@dataclass(frozen=True, slots=True)
class UserConfirmation:
    action: str
    prompted_at: float
    confirmed_at: float


class UserPromptAdapter:
    """Capture the CLI prompt and affirmative response times for a guided action."""

    def __init__(
        self,
        *,
        read_input: Callable[[str], str] | None = None,
        clock: Callable[[], float] = time,
    ) -> None:
        self._read_input = input if read_input is None else read_input
        self._clock = clock

    def confirm(self, action: str, instruction: str) -> UserConfirmation | None:
        """Return a confirmation for y/yes, or None for any other response or EOF."""
        prompted_at = self._clock()
        try:
            answer = self._read_input(f"{instruction}\nAction complete? [y/N] ")
        except EOFError:
            return None
        if answer.strip().casefold() not in {"y", "yes"}:
            return None

        confirmed_at = self._clock()
        if confirmed_at < prompted_at:
            raise ValueError("confirmation clock moved backwards")
        return UserConfirmation(action, prompted_at, confirmed_at)


@dataclass(frozen=True, slots=True)
class DbcPrior:
    """Parsed reference DBC with provenance and an explicit hypothesis status."""

    source_path: Path
    database: Database
    verified: Literal[False] = field(default=False, init=False)


class PriorLoader:
    """Load an optional DBC hypothesis. File and parser errors propagate."""

    @staticmethod
    def load(path: str | Path | None = None) -> DbcPrior | None:
        if path is None:
            return None
        source_path = Path(path).resolve()
        # With database_format="dbc", cantools returns a CAN database.
        database = cast(Database, load_file(source_path, database_format="dbc", strict=True))
        return DbcPrior(source_path, database)
