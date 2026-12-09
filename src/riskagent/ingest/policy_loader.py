"""Load policies from Markdown files with YAML front matter ("policies as data")."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from riskagent.domain.models import Chunk, DocKind

_REQUIRED = ("id", "version", "valid_from", "status", "severity")
_STATUSES = {"vigente", "derogada"}
_SEVERITIES = {"alta", "media", "baja"}
_NUMERAL = re.compile(r"^(?P<numeral>\d+\.\d+)\s+(?P<text>.*)$")


class PolicyFormatError(ValueError):
    """A policy file does not follow the expected format."""


def _split_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n"):
        raise PolicyFormatError("policy file has no front matter")
    end = raw.find("\n---\n", 4)
    if end == -1:
        raise PolicyFormatError("policy front matter is not closed")
    meta = yaml.safe_load(raw[4:end])
    if not isinstance(meta, dict):
        raise PolicyFormatError("policy front matter must be a mapping")
    return meta, raw[end + 5 :]


def _validate(meta: dict[str, Any]) -> None:
    for key in _REQUIRED:
        if meta.get(key) is None:
            raise PolicyFormatError(f"policy front matter is missing '{key}'")
    if meta["status"] not in _STATUSES:
        raise PolicyFormatError(f"invalid status {meta['status']!r}")
    if meta["severity"] not in _SEVERITIES:
        raise PolicyFormatError(f"invalid severity {meta['severity']!r}")
    if not isinstance(meta["valid_from"], date):
        raise PolicyFormatError("valid_from must be an ISO date")
    if meta["status"] == "derogada" and not isinstance(meta.get("valid_to"), date):
        raise PolicyFormatError("a repealed policy must declare valid_to")


def _numerals(body: str) -> list[tuple[str, str]]:
    items: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _NUMERAL.match(line)
        if match:
            items.append((match["numeral"], [match["text"]]))
        elif items:
            items[-1][1].append(line)
    return [(numeral, " ".join(" ".join(parts).split())) for numeral, parts in items]


def parse_policy(raw: str) -> list[Chunk]:
    """Parse one policy file into one chunk per numeral."""
    meta, body = _split_front_matter(raw)
    _validate(meta)
    numerals = _numerals(body)
    if not numerals:
        raise PolicyFormatError(f"policy {meta['id']} has no numeral")
    return [
        Chunk(
            chunk_id=f"{meta['id']}/v{meta['version']}/{numeral}",
            doc_id=str(meta["id"]),
            kind=DocKind.POLICY,
            clause=numeral,
            text=text,
            version=int(meta["version"]),
            valid_from=meta["valid_from"],
            valid_to=meta.get("valid_to"),
            status=meta["status"],
            severity=meta["severity"],
        )
        for numeral, text in numerals
    ]


def load_policies_dir(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.md")):
        for chunk in parse_policy(path.read_text(encoding="utf-8")):
            if chunk.chunk_id in seen:
                raise PolicyFormatError(f"duplicate chunk id {chunk.chunk_id} in {path.name}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks
