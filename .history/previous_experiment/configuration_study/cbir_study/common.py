from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


class StudyError(ValueError):
    """An actionable input or study-protocol error."""


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fingerprint():
    return fingerprint({p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise StudyError(f"Không đọc được JSON {path}: {exc}") from exc


def atomic_text(path: Path, text: str, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows, fields=None):
    import io
    rows = list(rows)
    fields = list(fields or (list(rows[0]) if rows else []))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\r\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue(), encoding="utf-8-sig")


def read_csv(path: Path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise StudyError(f"CSV thiếu hoặc lặp tên cột: {path}")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise StudyError(f"CSV có dòng thừa hoặc thiếu trường: {path}")
            return rows
    except OSError as exc:
        raise StudyError(f"Không đọc được CSV {path}: {exc}") from exc


def require_columns(rows, columns, name):
    if not rows or not set(columns).issubset(rows[0]):
        raise StudyError(f"{name} cần các cột: {', '.join(columns)}")
