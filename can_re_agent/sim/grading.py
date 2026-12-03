"""Compare the active, named signals in a discovery DBC to a simulator run."""

import json
import math
from collections import defaultdict

from rich import box
from rich.console import Console
from rich.table import Table

from can_re_agent.compiler.dbc_builder import load_dbc
from can_re_agent.sim.layout import CORE_NAMES, Field

CONTINUOUS_SIGNALS = {"speed", "steering", "neutral_rpm", "throttle"}

def _number_match(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)


def _error(actual, expected):
    if expected == 0:
        return "0%" if _number_match(actual, 0) else f"n/a (abs {abs(actual):.4g})"
    return f"{100 * abs(actual - expected) / abs(expected):.4g}%"


def grade(dbc_path, truth_path, console=None):
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if (not isinstance(truth, dict) or truth.get("version") != 1
            or not isinstance(truth.get("signals"), dict) or set(truth["signals"]) != CORE_NAMES):
        raise ValueError("expected a version 1 simulator truth file containing all core signals")
    try:
        fields = {name: Field(**data) for name, data in truth["signals"].items()}
    except TypeError as exc:
        raise ValueError(f"invalid signal in simulator truth: {exc}") from exc
    actual = defaultdict(list)
    for msg in load_dbc(dbc_path).messages:
        for sig in msg.signals:
            actual[sig.name].append((msg, sig))

    console = console or Console()
    table = Table(title="DBC accuracy", box=box.SIMPLE, padding=0)
    table.add_column("Signal", min_width=max(map(len, fields)))
    for column in ("CAN ID", "Start", "Bits", "Order", "Signed", "Scale err", "Offset err", "Result"):
        table.add_column(column, overflow="fold")

    matched = 0
    for name, field in sorted(fields.items()):
        matches = actual[name]
        if len(matches) != 1:
            table.add_row(name, *(["-"] * 7), "missing" if not matches else "ambiguous")
            continue
        msg, sig = matches[0]
        checks = (
            msg.frame_id == field.arbitration_id and not msg.is_extended_frame,
            sig.start == field.start_bit, sig.length == field.bit_length,
            field.bit_length == 1 or sig.byte_order == field.byte_order,
            sig.is_signed == field.is_signed,
        )
        if name in CONTINUOUS_SIGNALS:
            scale_ok = abs(sig.scale - field.scale) <= 0.01 * abs(field.scale)
            offset_ok = abs(sig.offset - field.offset) <= max(0.1, 0.01 * abs(field.offset))
        else:
            scale_ok = _number_match(sig.scale, field.scale)
            offset_ok = _number_match(sig.offset, field.offset)
        passed = all(checks) and scale_ok and offset_ok
        matched += int(passed)
        table.add_row(name, *("yes" if check else "no" for check in checks),
                      _error(sig.scale, field.scale), _error(sig.offset, field.offset),
                      "match" if passed else "mismatch", style="green" if passed else "yellow")

    console.print(table)
    console.print(f"Overall accuracy {matched}/{len(fields)} ({matched / len(fields):.1%})")
