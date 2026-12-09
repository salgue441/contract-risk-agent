"""Load policies from two interchangeable formats, auto-detected:

* Markdown with YAML front matter (the project's own "policies as data" format), and
* the plain-text annex format::

      POL-05 — Condiciones de pago
      Versión: 1 | Vigente desde: 2024-06-01 | Severidad: media
      5.1 El plazo de pago ...

  A repealed policy carries ``Estado: DEROGADA el <fecha>`` instead of a severity, and its id may
  carry a ``-vN`` suffix (``POL-02-v1``). The id is normalised to ``POL-02`` and the suffix is the
  version when no ``Versión`` field is given.

Severity of a repealed policy that declares none: ``baja``. A repealed policy is never valid on
any date after its end, so it can never be cited; the value only satisfies the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

import yaml

from riskagent.domain.models import Chunk, DocKind, PolicyStatus, Severity

_STATUSES = {"vigente", "derogada"}
_SEVERITIES = {"alta", "media", "baja"}
REPEALED_DEFAULT_SEVERITY: Severity = "baja"

_NUMERAL = re.compile(r"^(?P<numeral>\d+\.\d+)[.)]?\s+(?P<text>.*)$")
_ID = r"(?P<id>[A-Za-z]{2,10}-\d+[A-Za-z]?)(?:-v(?P<ver>\d+))?"
_PLAIN_HEADER = re.compile(rf"^#*\s*{_ID}\s*(?:[—–:]|\s-)\s*(?P<title>.+)$", re.IGNORECASE)
_DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})"
_VERSION = re.compile(r"Versi[oó]n\s*:\s*(\d+)", re.IGNORECASE)
_FROM = re.compile(rf"Vigente\s+desde\s*:\s*{_DATE}", re.IGNORECASE)
_SEVERITY = re.compile(r"Severidad\s*:\s*([^\s|,.;]+)", re.IGNORECASE)
_STATE = re.compile(r"Estado\s*:\s*([^|]*)", re.IGNORECASE)
_REPEALED = re.compile(r"derogad[ao]\b", re.IGNORECASE)
_ANY_DATE = re.compile(_DATE)


class PolicyFormatError(ValueError):
    """A policy file does not follow the expected format."""


@dataclass(frozen=True)
class PolicyDoc:
    id: str
    title: str | None
    version: int
    valid_from: date
    valid_to: date | None
    status: PolicyStatus
    severity: Severity
    chunks: tuple[Chunk, ...]

    def with_valid_to(self, valid_to: date) -> PolicyDoc:
        chunks = tuple(c.model_copy(update={"valid_to": valid_to}) for c in self.chunks)
        return PolicyDoc(
            self.id,
            self.title,
            self.version,
            self.valid_from,
            valid_to,
            self.status,
            self.severity,
            chunks,
        )


def normalize_policy_id(raw_id: str) -> tuple[str, int | None]:
    """``POL-02-v1`` -> (``POL-02``, 1); a plain id keeps ``None`` as version."""
    match = re.fullmatch(_ID, raw_id.strip(), re.IGNORECASE)
    if not match:
        return raw_id.strip(), None
    ver = match["ver"]
    return match["id"].upper(), int(ver) if ver else None


def _safe_date(text: str, field: str) -> date:
    try:
        if "/" in text:
            day, month, year = (int(p) for p in text.split("/"))
            return date(year, month, day)
        return date.fromisoformat(text)
    except ValueError:
        raise PolicyFormatError(f"invalid date {text!r} in '{field}'") from None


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


def _split_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n"):
        raise PolicyFormatError("policy file has no front matter")
    end = raw.find("\n---\n", 4)
    if end == -1:
        raise PolicyFormatError("policy front matter is not closed")
    try:
        meta = yaml.safe_load(raw[4:end])
    except yaml.YAMLError as exc:
        raise PolicyFormatError(f"policy front matter is not valid YAML: {exc}") from None
    if not isinstance(meta, dict):
        raise PolicyFormatError("policy front matter must be a mapping")
    return meta, raw[end + 5 :]


def _from_front_matter(raw: str) -> PolicyDoc:
    meta, body = _split_front_matter(raw)
    for key in ("id", "version", "valid_from", "status"):
        if meta.get(key) is None:
            raise PolicyFormatError(f"policy front matter is missing '{key}'")
    if meta["status"] not in _STATUSES:
        raise PolicyFormatError(f"invalid status {meta['status']!r}")
    if meta.get("severity") is None and meta["status"] != "derogada":
        raise PolicyFormatError("policy front matter is missing 'severity'")
    severity = meta.get("severity") or REPEALED_DEFAULT_SEVERITY
    if severity not in _SEVERITIES:
        raise PolicyFormatError(f"invalid severity {severity!r}")
    if not isinstance(meta["valid_from"], date):
        raise PolicyFormatError("valid_from must be an ISO date")
    valid_to = meta.get("valid_to")
    if valid_to is not None and not isinstance(valid_to, date):
        raise PolicyFormatError("valid_to must be an ISO date")
    if meta["status"] == "derogada" and valid_to is None:
        raise PolicyFormatError("a repealed policy must declare valid_to")
    policy_id, suffix_version = normalize_policy_id(str(meta["id"]))
    try:
        version = int(meta["version"])
    except (TypeError, ValueError):
        raise PolicyFormatError(f"invalid version {meta['version']!r}") from None
    if suffix_version is not None and suffix_version != version:
        raise PolicyFormatError(f"id suffix -v{suffix_version} contradicts version {version}")
    title = str(meta["title"]) if meta.get("title") else None
    return _build(
        policy_id, title, version, meta["valid_from"], valid_to, meta["status"], severity, body
    )


def _from_plain_text(raw: str) -> PolicyDoc:
    lines = raw.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip()), None)
    if start is None:
        raise PolicyFormatError("the file is empty")
    header = _PLAIN_HEADER.match(lines[start].strip())
    if not header:
        raise PolicyFormatError(
            f"first line {lines[start].strip()[:60]!r} is not a policy header; expected "
            "'POL-05 — Título' (id, dash, title) or a Markdown file with front matter"
        )
    body_start = next(
        (i for i in range(start + 1, len(lines)) if _NUMERAL.match(lines[i].strip())), len(lines)
    )
    meta = " ".join(" ".join(lines[start + 1 : body_start]).split())
    policy_id = header["id"].upper()
    suffix_version = int(header["ver"]) if header["ver"] else None

    version_match = _VERSION.search(meta)
    if version_match:
        version = int(version_match[1])
        if suffix_version is not None and suffix_version != version:
            raise PolicyFormatError(
                f"id suffix -v{suffix_version} contradicts 'Versión: {version}'"
            )
    elif suffix_version is not None:
        version = suffix_version
    else:
        raise PolicyFormatError("missing 'Versión: N' in the header line under the title")

    from_match = _FROM.search(meta)
    if not from_match:
        raise PolicyFormatError("missing 'Vigente desde: AAAA-MM-DD' in the header line")
    valid_from = _safe_date(from_match[1], "Vigente desde")

    status: PolicyStatus = "vigente"
    valid_to: date | None = None
    state = _STATE.search(meta)
    if state:
        if _REPEALED.search(state[1]):
            status = "derogada"
            end = _ANY_DATE.search(state[1])
            if end is None:
                raise PolicyFormatError(
                    "a repealed policy needs its end date, e.g. 'Estado: DEROGADA el 2026-01-15'"
                )
            valid_to = _safe_date(end[1], "Estado")
        elif not re.match(r"\s*vigente", state[1], re.IGNORECASE):
            raise PolicyFormatError(
                f"unrecognised Estado {state[1][:40]!r}; use VIGENTE or DEROGADA el <fecha>"
            )

    severity_match = _SEVERITY.search(meta)
    if severity_match:
        severity = severity_match[1].lower()
        if severity not in _SEVERITIES:
            raise PolicyFormatError(
                f"invalid severity {severity_match[1]!r}; use alta, media or baja"
            )
    elif status == "derogada":
        severity = REPEALED_DEFAULT_SEVERITY
    else:
        raise PolicyFormatError("missing 'Severidad: alta|media|baja' in the header line")

    return _build(
        policy_id,
        header["title"].strip(),
        version,
        valid_from,
        valid_to,
        status,
        cast(Severity, severity),
        "\n".join(lines[body_start:]),
    )


def _build(
    policy_id: str,
    title: str | None,
    version: int,
    valid_from: date,
    valid_to: date | None,
    status: PolicyStatus,
    severity: Severity,
    body: str,
) -> PolicyDoc:
    numerals = _numerals(body)
    if not numerals:
        raise PolicyFormatError(
            f"policy {policy_id} has no numeral (expected clauses numbered like '5.1 text')"
        )
    seen: set[str] = set()
    for numeral, _ in numerals:
        if numeral in seen:
            raise PolicyFormatError(f"policy {policy_id} repeats numeral {numeral}")
        seen.add(numeral)
    chunks = tuple(
        Chunk(
            chunk_id=f"{policy_id}/v{version}/{numeral}",
            doc_id=policy_id,
            kind=DocKind.POLICY,
            clause=numeral,
            text=text,
            version=version,
            valid_from=valid_from,
            valid_to=valid_to,
            status=status,
            severity=severity,
        )
        for numeral, text in numerals
    )
    return PolicyDoc(policy_id, title, version, valid_from, valid_to, status, severity, chunks)


def is_front_matter(raw: str) -> bool:
    return raw.lstrip("\ufeff").startswith("---")


def looks_like_plain_policy(raw: str) -> bool:
    """Cheap sniff used for kind detection: a header line plus a ``Vigente desde`` field."""
    first = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    return bool(_PLAIN_HEADER.match(first)) and bool(_FROM.search(raw[:1500]))


def parse_policy_document(raw: str) -> PolicyDoc:
    """Parse one policy file (either format, auto-detected)."""
    raw = raw.lstrip("\ufeff").replace("\r\n", "\n")
    if is_front_matter(raw):
        return _from_front_matter(raw)
    return _from_plain_text(raw)


def parse_policy(raw: str) -> list[Chunk]:
    """Parse one policy file into one chunk per numeral."""
    return list(parse_policy_document(raw).chunks)


def load_policies_dir(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted([*directory.glob("*.md"), *directory.glob("*.txt")]):
        try:
            parsed = parse_policy(path.read_text(encoding="utf-8"))
        except PolicyFormatError as exc:
            raise PolicyFormatError(f"{path.name}: {exc}") from exc
        for chunk in parsed:
            if chunk.chunk_id in seen:
                raise PolicyFormatError(f"duplicate chunk id {chunk.chunk_id} in {path.name}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks
