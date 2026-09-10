"""Small JSON and JSONL helpers used by the FEVER pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def index_unique(rows: Iterable[Mapping], key: str) -> dict[str, dict]:
    result = {}
    for source in rows:
        value = dict(source)
        identifier = str(value.get(key, ""))
        if not identifier or identifier in result:
            raise ValueError(f"missing or duplicate {key}: {identifier!r}")
        result[identifier] = value
    return result
