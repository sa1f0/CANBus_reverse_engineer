"""Seeded, non-overlapping classic CAN fields, in DBC start-bit notation."""

import random
import secrets
from dataclasses import asdict, dataclass

from cantools.database.can import Message, Signal
from cantools.database.conversion import BaseConversion


# Independent body, lighting, powertrain and chassis transmitters.
GROUPS = (
    (20, ("door_open", "lock", "unlock", "gear_selector")),
    (20, ("left_blinker", "right_blinker", "brake_switch")),
    (20, ("neutral_rpm", "throttle")),
    (50, ("steering", "speed")),
)
CORE_NAMES = {name for _, names in GROUPS for name in names}


@dataclass(frozen=True)
class Field:
    arbitration_id: int
    start_bit: int
    bit_length: int
    byte_order: str
    is_signed: bool
    scale: float
    offset: float

    def signal(self, name):
        conversion = BaseConversion.factory(scale=self.scale, offset=self.offset)
        return Signal(name, self.start_bit, self.bit_length, byte_order=self.byte_order,
                      is_signed=self.is_signed, conversion=conversion)


@dataclass(frozen=True)
class Decoy:
    arbitration_id: int
    rate_hz: int
    phase: int
    counter_bits: int
    sensor_phase: float


@dataclass
class Layout:
    seed: int
    signals: dict[str, Field]
    decoys: tuple[Decoy, ...]

    def truth(self):
        return {"version": 1, **asdict(self)}

    def messages(self):
        for rate, names in GROUPS:
            frame_id = self.signals[names[0]].arbitration_id
            yield rate, Message(frame_id, f"ECU_{frame_id:X}", 8,
                                [self.signals[n].signal(n) for n in names], strict=True)


def _calibration(name, rng):
    # Discrete physical values remain 0/1 or P/R/N/D = 0/1/2/3.
    if name in ("speed", "neutral_rpm", "steering", "throttle"):
        # The 14 m/s speed peak needs all 16 unsigned bits. At each steering
        # resolution, ±400 degrees exceeds signed 15-bit range and fits in 16.
        scales = {"speed": (0.00025, 0.00032, 0.0004), "neutral_rpm": (0.125, 0.25, 0.5),
                  "steering": (0.014, 0.0175, 0.02), "throttle": (0.05, 0.1, 0.125)}
        scale = rng.choice(scales[name])
        return (12 if name == "throttle" else 16), scale, -rng.randint(1, 200) * scale
    width = 2 if name == "gear_selector" else 1
    return (width, 1, 0) if rng.getrandbits(1) else (width, -1, (1 << width) - 1)


def _positions(length, order):
    for linear in range(65 - length):
        # In a Motorola field, linear bit 0 is the MSB of the first byte.
        bits = [bit if order == "little_endian" else bit ^ 7 for bit in range(linear, linear + length)]
        yield bits[0], sum(1 << bit for bit in bits)


def generate_layout(seed=None):
    seed = secrets.randbits(64) if seed is None else seed
    rng = random.Random(seed)
    count = rng.randint(20, 25)
    ids = rng.sample(range(0x80, 0x780), len(GROUPS) + count)
    signals = {}
    for frame_id, (_, names) in zip(ids, GROUPS):
        used = 0
        for name in names:
            width, scale, offset = _calibration(name, rng)
            order = rng.choice(("little_endian", "big_endian"))
            if name == "gear_selector":
                # The guided trial interprets the observed states as P/R/N/D = 0/1/2/3.
                order, scale, offset = "little_endian", 1, 0
                positions = [(s, m) for s, m in _positions(width, order) if s % 8 == 0]
            else:
                positions = _positions(width, order)
            start, mask = rng.choice([(s, m) for s, m in positions if not used & m])
            used |= mask
            signals[name] = Field(frame_id, start, width, order, name == "steering", scale, offset)

    rates = [100, 50, 20, 20, 20] + [10] * (count - 5)
    rng.shuffle(rates)
    decoys = tuple(Decoy(frame_id, rate, rng.randrange(100 // rate), (4, 8)[i % 2],
                         rng.uniform(0, 6.28))
                   for i, (frame_id, rate) in enumerate(zip(ids[len(GROUPS):], rates)))
    return Layout(seed, signals, decoys)
