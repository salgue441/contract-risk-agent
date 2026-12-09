"""Incremental ingestion: reindex only files whose content (or embedding model, or derived end
date) changed. A malformed file is reported and skipped; it never stops the others."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from riskagent.guards.injection import INJECTION_FLAG, InjectionScanner
from riskagent.ingest.contract_chunker import ContractDoc
from riskagent.ingest.documents import (
    DocSummary,
    DocumentError,
    Kind,
    discover_sources,
    parse_document,
    summarize,
)
from riskagent.ingest.policy_loader import PolicyDoc
from riskagent.retrieval.embeddings import Embedder
from riskagent.retrieval.store import ChunkStore


@dataclass
class IngestReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    flagged: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    documents: dict[str, DocSummary] = field(default_factory=dict)
    chunk_count: int = 0


@dataclass
class _Parsed:
    source: str
    raw: bytes
    doc: PolicyDoc | ContractDoc
    derived_end: date | None = None


class IngestService:
    def __init__(self, store: ChunkStore, embedder: Embedder, scanner: InjectionScanner) -> None:
        self._store = store
        self._embedder = embedder
        self._scanner = scanner

    def ingest_dir(self, data_dir: Path) -> IngestReport:
        report = IngestReport()
        sources = discover_sources(data_dir)
        known = self._store.sources()

        parsed = self._parse_all(sources, report)
        self._apply_supersession(parsed, report)

        for item in sorted(parsed, key=lambda p: p.source):
            report.documents[item.source] = summarize(item.source, item.doc)
            end = item.derived_end.isoformat() if item.derived_end else ""
            digest = hashlib.sha256(
                item.raw + b"|" + self._embedder.model_id.encode() + b"|" + end.encode()
            ).hexdigest()
            if known.get(item.source) == digest:
                report.skipped.append(item.source)
                continue
            # an embedder or store failure is systemic, not a bad file: let it surface
            chunks = self._scanner.flag_chunks(list(item.doc.chunks))
            vectors = self._embedder.embed_documents([c.text for c in chunks])
            self._store.upsert(item.source, digest, chunks, vectors)
            report.indexed.append(item.source)
            report.chunk_count += len(chunks)
            report.flagged += [c.ref for c in chunks if INJECTION_FLAG in c.flags]

        for source in sorted(set(known) - set(sources)):
            self._store.delete_source(source)
            report.removed.append(source)
        return report

    def _parse_all(self, sources: dict[str, Path], report: IngestReport) -> list[_Parsed]:
        parsed: list[_Parsed] = []
        for source in sorted(sources):
            kind: Kind = "policy" if source.startswith("policies/") else "contract"
            path = sources[source]
            try:
                raw = path.read_bytes()
                doc = parse_document(kind, path.name, raw.decode("utf-8-sig"))
            except UnicodeDecodeError:
                report.errors[source] = f"{source}: file is not valid UTF-8 text"
            except DocumentError as exc:
                report.errors[source] = f"{source}: {str(exc).removeprefix(path.name + ': ')}"
            except Exception as exc:
                report.errors[source] = f"{source}: unexpected {type(exc).__name__}: {exc}"
            else:
                parsed.append(_Parsed(source, raw, doc))
        return self._drop_duplicates(parsed, report)

    @staticmethod
    def _drop_duplicates(parsed: list[_Parsed], report: IngestReport) -> list[_Parsed]:
        """Two files defining the same policy id+version, or the same contract id, would overwrite
        each other's chunks; the first (by path) wins and the other is reported."""
        kept: list[_Parsed] = []
        owner: dict[tuple[str, str, int | None], str] = {}
        key: tuple[str, str, int | None]
        for item in parsed:
            doc = item.doc
            if isinstance(doc, PolicyDoc):
                key = ("policy", doc.id, doc.version)
                label = f"policy {doc.id} version {doc.version}"
            else:
                key = ("contract", doc.doc_id, None)
                label = f"contract {doc.doc_id}"
            if key in owner:
                report.errors[item.source] = (
                    f"{item.source}: duplicate {label} (already defined in {owner[key]}); "
                    "rename the id/version or delete one of the files"
                )
                continue
            owner[key] = item.source
            kept.append(item)
        return kept

    @staticmethod
    def _apply_supersession(parsed: list[_Parsed], report: IngestReport) -> None:
        """An older version without an end date stops being valid when the next version starts."""
        by_id: dict[str, list[_Parsed]] = {}
        for item in parsed:
            if isinstance(item.doc, PolicyDoc):
                by_id.setdefault(item.doc.id, []).append(item)
        for versions in by_id.values():
            versions.sort(key=lambda p: p.doc.version if isinstance(p.doc, PolicyDoc) else 0)
            for older, newer in zip(versions, versions[1:], strict=False):
                old_doc, new_doc = older.doc, newer.doc
                assert isinstance(old_doc, PolicyDoc) and isinstance(new_doc, PolicyDoc)
                if old_doc.valid_to is not None:
                    continue
                if new_doc.valid_from <= old_doc.valid_from:
                    report.warnings.append(
                        f"{older.source}: version {old_doc.version} of {old_doc.id} has no end "
                        f"date and version {new_doc.version} does not start after it "
                        f"({new_doc.valid_from} <= {old_doc.valid_from}); left as is"
                    )
                    continue
                older.doc = old_doc.with_valid_to(new_doc.valid_from)
                older.derived_end = new_doc.valid_from
