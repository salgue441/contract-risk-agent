"""Incremental ingestion: reindex only files whose content (or embedding model) changed."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from riskagent.domain.models import Chunk
from riskagent.guards.injection import INJECTION_FLAG, InjectionScanner
from riskagent.ingest.contract_chunker import split_contract
from riskagent.ingest.policy_loader import parse_policy
from riskagent.retrieval.embeddings import Embedder
from riskagent.retrieval.store import ChunkStore


@dataclass
class IngestReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    flagged: list[str] = field(default_factory=list)
    chunk_count: int = 0


class IngestService:
    def __init__(self, store: ChunkStore, embedder: Embedder, scanner: InjectionScanner) -> None:
        self._store = store
        self._embedder = embedder
        self._scanner = scanner

    def ingest_dir(self, data_dir: Path) -> IngestReport:
        report = IngestReport()
        sources = self._discover(data_dir)
        known = self._store.sources()

        for source in sorted(sources):
            path = sources[source]
            raw = path.read_bytes()
            digest = hashlib.sha256(raw + b"|" + self._embedder.model_id.encode()).hexdigest()
            if known.get(source) == digest:
                report.skipped.append(source)
                continue
            chunks = self._scanner.flag_chunks(self._parse(source, path, raw.decode("utf-8")))
            vectors = self._embedder.embed_documents([c.text for c in chunks])
            self._store.upsert(source, digest, chunks, vectors)
            report.indexed.append(source)
            report.chunk_count += len(chunks)
            report.flagged += [c.ref for c in chunks if INJECTION_FLAG in c.flags]

        for source in sorted(set(known) - set(sources)):
            self._store.delete_source(source)
            report.removed.append(source)
        return report

    @staticmethod
    def _discover(data_dir: Path) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for folder in ("policies", "contracts"):
            for path in sorted((data_dir / folder).glob("*.md")):
                found[f"{folder}/{path.name}"] = path
        return found

    @staticmethod
    def _parse(source: str, path: Path, text: str) -> list[Chunk]:
        if source.startswith("policies/"):
            return parse_policy(text)
        return split_contract(path.stem, text)
