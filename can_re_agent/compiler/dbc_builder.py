"""Compile verified discovery findings and round-trip them through cantools."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from cantools.database import dump_file, load_file
from cantools.database.can import Database, Message, Signal
from cantools.database.conversion import BaseConversion

from can_re_agent.agent.orchestrator import DiscoveryReport

COMMENT_PREFIX = "CAN discovery report: "


def load_dbc(path: str | Path) -> Database:
    """Load a strict DBC, accepting UTF-8 and the usual Windows-1252 encoding."""
    path = Path(path)
    try:
        path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        encoding = "cp1252"
    else:
        encoding = "utf-8-sig"
    return load_file(path, database_format="dbc", encoding=encoding, strict=True)


def flagged_reasons(database: Database) -> dict[str, tuple[str, ...]] | None:
    """Read report metadata. None means the DBC has no discovery confidence data."""
    comment = database.comment or ""
    if not comment.startswith(COMMENT_PREFIX):
        return None
    return {name: tuple(reasons) for name, reasons in json.loads(comment[len(COMMENT_PREFIX):]).items()}


def build_database(report: DiscoveryReport) -> Database:
    """Build a strict database with flagged findings represented in a global CM_."""
    if report.high_confidence.keys() & report.flagged.keys():
        raise ValueError("a finding cannot be both verified and flagged")
    groups = defaultdict(list)
    for name, finding in sorted(report.high_confidence.items()):
        field = finding.candidate
        if field is None or finding.reasons:
            raise ValueError(f"verified finding {name!r} must have a field and no flags")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"invalid DBC signal identifier {name!r}")
        if not math.isfinite(field.scale) or not math.isfinite(field.offset):
            raise ValueError(f"nonfinite scale or offset for {name!r}")
        if field.bit_length < 1 or field.start_bit < 0:
            raise ValueError(f"invalid bit range for {name!r}")
        low = -(1 << (field.bit_length - 1)) if field.is_signed else 0
        high = low + (1 << field.bit_length) - 1
        physical = [raw * field.scale + field.offset for raw in (low, high)]
        groups[field.message_key].append(Signal(
            name, field.start_bit, field.bit_length, byte_order=field.byte_order,
            is_signed=field.is_signed, unit=finding.unit or None,
            conversion=BaseConversion.factory(scale=field.scale, offset=field.offset),
            minimum=min(physical), maximum=max(physical),
        ))

    messages = []
    seen_ids = set()
    for key, signals in sorted(groups.items(), key=lambda entry: (
        entry[0].arbitration_id, entry[0].is_extended_id, entry[0].dlc, entry[0].is_fd
    )):
        identity = key.arbitration_id, key.is_extended_id
        if identity in seen_ids:
            raise ValueError(f"DBC requires one layout per CAN identifier and format: {key.arbitration_id:#x}")
        seen_ids.add(identity)
        suffix = "X" if key.is_extended_id else "S"
        messages.append(Message(
            key.arbitration_id, f"CAN_{suffix}_{key.arbitration_id:X}", key.dlc, signals,
            is_extended_frame=key.is_extended_id, is_fd=key.is_fd, strict=True,
        ))

    flags = {name: finding.reasons for name, finding in report.flagged.items()}
    return Database(messages=messages, comment=COMMENT_PREFIX + json.dumps(flags, sort_keys=True), strict=True)


def _layouts(database: Database) -> dict:
    return {
        (message.frame_id, message.is_extended_frame, msg_signal.name): (
            message.length, message.is_fd, msg_signal.start, msg_signal.length, msg_signal.byte_order,
            msg_signal.is_signed, msg_signal.scale, msg_signal.offset, msg_signal.unit,
        )
        for message in database.messages for msg_signal in message.signals
    }


def compile_dbc(report: DiscoveryReport, path: str | Path) -> Database:
    """Save and strictly reload a staged DBC before replacing the destination."""
    path = Path(path)
    database = build_database(report)
    with NamedTemporaryFile(dir=path.parent, suffix=".dbc", delete=False) as scratch:
        staged = Path(scratch.name)
    try:
        encoding = "cp1252"
        try:
            for message in database.messages:
                for signal in message.signals:
                    (signal.unit or "").encode(encoding)
        except UnicodeEncodeError:
            encoding = "utf-8"
        dump_file(database, staged, database_format="dbc", encoding=encoding)
        verified = load_dbc(staged)
        if _layouts(verified) != _layouts(database) or flagged_reasons(verified) != flagged_reasons(database):
            raise ValueError("DBC round trip changed signal fields or flagged reasons")
        staged.replace(path)
        return verified
    finally:
        staged.unlink(missing_ok=True)
