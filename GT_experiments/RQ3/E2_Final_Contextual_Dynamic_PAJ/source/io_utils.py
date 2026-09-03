from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from multiagent import common


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    values = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL {path}:{line_number}") from exc
    return values


def append_jsonl(path: str | Path, value: Mapping) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(common.to_native(dict(value)), ensure_ascii=False) + "\n")


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(common.to_native(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def index_unique(rows: Iterable[Mapping], key: str) -> dict[str, dict]:
    result = {}
    for source in rows:
        value = dict(source)
        identifier = str(value.get(key, ""))
        if not identifier or identifier in result:
            raise ValueError(f"missing or duplicate {key}: {identifier!r}")
        result[identifier] = value
    return result

