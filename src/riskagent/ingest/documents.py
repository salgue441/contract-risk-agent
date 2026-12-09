"""Parsing, kind detection and safe adding of single documents (policies and contracts).

Everything that can reject a document runs *before* anything is written to disk.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from riskagent.ingest.contract_chunker import (
    ContractDoc,
    ContractFormatError,
    looks_like_contract,
    parse_contract,
)
from riskagent.ingest.policy_loader import (
    PolicyDoc,
    PolicyFormatError,
    is_front_matter,
    looks_like_plain_policy,
    parse_policy_document,
)

if TYPE_CHECKING:
    from riskagent.ingest.service import IngestReport

Kind = Literal["policy", "contract"]
FOLDERS: dict[Kind, str] = {"policy": "policies", "contract": "contracts"}
ALLOWED_SUFFIXES = (".md", ".txt")
MAX_DOCUMENT_BYTES = 500_000

_FILENAME = re.compile(r"^[\w][\w .\-]{0,120}$")


class DocumentError(ValueError):
    """A document (or its file name) cannot be accepted. The message says what was expected."""


@dataclass(frozen=True)
class DocSummary:
    """What the parser understood about one document (shown to the user to confirm)."""

    source: str
    kind: Kind
    doc_id: str
    title: str | None
    chunks: int
    version: int | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    status: str | None = None
    severity: str | None = None

    def describe(self) -> str:
        if self.kind == "contract":
            return f"contrato {self.doc_id}: {self.chunks} chunks (titulo: {self.title or '-'})"
        end = self.valid_to.isoformat() if self.valid_to else "sin fin"
        return (
            f"politica {self.doc_id} version {self.version}: {self.chunks} chunks, "
            f"vigente {self.valid_from} -> {end}, estado {self.status}, severidad {self.severity}"
        )


def validate_filename(filename: str) -> str:
    """Reject anything that is not a plain ``name.md`` / ``name.txt`` (no paths, no traversal)."""
    if not isinstance(filename, str) or not filename.strip():
        raise DocumentError("filename is empty")
    if (
        filename != filename.strip()
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or ":" in filename
        or "\x00" in filename
    ):
        raise DocumentError(
            f"invalid filename {filename!r}: it must be a bare file name without path separators"
        )
    if not filename.lower().endswith(ALLOWED_SUFFIXES):
        raise DocumentError(
            f"invalid filename {filename!r}: extension must be one of {', '.join(ALLOWED_SUFFIXES)}"
        )
    if not _FILENAME.match(filename):
        raise DocumentError(
            f"invalid filename {filename!r}: use letters, digits, '.', '-', '_' or spaces"
        )
    return filename


def detect_kind(filename: str, text: str) -> Kind:
    """Guess policy vs contract from content (never from the file name)."""
    if is_front_matter(text) or looks_like_plain_policy(text):
        return "policy"
    if looks_like_contract(text):
        return "contract"
    raise DocumentError(
        f"{filename}: cannot tell whether this is a policy or a contract. A policy starts with "
        "'POL-05 — Título' followed by 'Versión: N | Vigente desde: AAAA-MM-DD | Severidad: x'; "
        "a contract has clauses such as 'Cláusula 1.'. Pass the kind explicitly to override."
    )


def parse_document(kind: Kind, filename: str, text: str) -> PolicyDoc | ContractDoc:
    try:
        if kind == "policy":
            return parse_policy_document(text)
        return parse_contract(Path(filename).stem, text)
    except (PolicyFormatError, ContractFormatError) as exc:
        raise DocumentError(f"{filename}: {exc}") from None
    except ValueError as exc:  # e.g. pydantic validation of an odd field
        raise DocumentError(f"{filename}: {exc}") from None


def summarize(source: str, doc: PolicyDoc | ContractDoc) -> DocSummary:
    if isinstance(doc, PolicyDoc):
        return DocSummary(
            source=source,
            kind="policy",
            doc_id=doc.id,
            title=doc.title,
            chunks=len(doc.chunks),
            version=doc.version,
            valid_from=doc.valid_from,
            valid_to=doc.valid_to,
            status=doc.status,
            severity=doc.severity,
        )
    return DocSummary(
        source=source, kind="contract", doc_id=doc.doc_id, title=doc.title, chunks=len(doc.chunks)
    )


@dataclass(frozen=True)
class AddResult:
    source: str
    path: Path
    replaced: bool
    summary: DocSummary | None
    report: IngestReport


def add_document(
    data_dir: Path,
    filename: str,
    text: str,
    kind: Kind | None,
    ingest: Callable[[], IngestReport],
) -> AddResult:
    """Validate, write into ``data_dir`` and run the incremental ingest.

    Raises :class:`DocumentError` (and leaves the folder as it was) when the document is invalid
    or when the ingest rejects it (for instance a duplicate policy id and version).
    """
    validate_filename(filename)
    if len(text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
        raise DocumentError(f"{filename}: document is larger than {MAX_DOCUMENT_BYTES} bytes")
    text = text.lstrip("\ufeff")
    resolved_kind: Kind = kind or detect_kind(filename, text)
    parsed = parse_document(resolved_kind, filename, text)  # validate before touching the disk
    source = f"{FOLDERS[resolved_kind]}/{filename}"
    _check_no_conflict(data_dir, source, parsed, filename)

    folder = data_dir / FOLDERS[resolved_kind]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if path.resolve().parent != folder.resolve():
        raise DocumentError(f"invalid filename {filename!r}")
    previous = path.read_bytes() if path.exists() else None
    path.write_text(text, encoding="utf-8", newline="\n")
    try:
        report = ingest()
    except Exception:
        _restore(path, previous)
        raise
    if source in report.errors:
        _restore(path, previous)
        ingest()  # bring the index back to the restored state
        raise DocumentError(report.errors[source])
    return AddResult(source, path, previous is not None, report.documents.get(source), report)


def _restore(path: Path, previous: bytes | None) -> None:
    if previous is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(previous)


def discover_sources(data_dir: Path) -> dict[str, Path]:
    """Policy and contract files (``.md`` / ``.txt``) under ``data_dir``, keyed by source name."""
    found: dict[str, Path] = {}
    for folder in FOLDERS.values():
        root = data_dir / folder
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            name = path.name
            if (
                path.is_file()
                and name.lower().endswith(ALLOWED_SUFFIXES)
                and not name.startswith((".", "_"))
                and not name.upper().startswith("README")
            ):
                found[f"{folder}/{name}"] = path
    return found


def _check_no_conflict(
    data_dir: Path, source: str, doc: PolicyDoc | ContractDoc, filename: str
) -> None:
    """Refuse a document that would collide with another file's policy id+version or contract id."""
    for other_source, path in discover_sources(data_dir).items():
        if other_source == source:
            continue
        other_kind: Kind = "policy" if other_source.startswith("policies/") else "contract"
        try:
            other = parse_document(other_kind, path.name, path.read_text(encoding="utf-8-sig"))
        except (DocumentError, OSError, UnicodeDecodeError):
            continue
        if (
            isinstance(doc, PolicyDoc)
            and isinstance(other, PolicyDoc)
            and (doc.id, doc.version) == (other.id, other.version)
        ):
            label = f"policy {doc.id} version {doc.version}"
        elif (
            isinstance(doc, ContractDoc)
            and isinstance(other, ContractDoc)
            and doc.doc_id == other.doc_id
        ):
            label = f"contract {doc.doc_id}"
        else:
            continue
        raise DocumentError(
            f"{filename}: duplicate {label} (already defined in {other_source}); change the "
            "id/version in the document or delete the other file first"
        )
