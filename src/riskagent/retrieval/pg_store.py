"""PostgreSQL + pgvector ChunkStore (vector search + Spanish full-text search).

NOTE: written against psycopg 3 and pgvector; the contract tests in
tests/retrieval/test_store_contract.py run against it when TEST_DATABASE_URL is set
(``docker compose up db``).
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Sequence
from datetime import date
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from riskagent.domain.models import Chunk, DocKind
from riskagent.retrieval.store import ScoredChunk
from riskagent.textutil import fold, tokenize

_COLUMNS = (
    "chunk_id, doc_id, kind, clause, version, text, valid_from, valid_to, status, severity, flags"
)
_VALID_ON = (
    "(kind <> 'policy' OR (valid_from IS NOT NULL AND valid_from <= %(as_of)s "
    "AND (valid_to IS NULL OR %(as_of)s < valid_to)))"
)


def _row_to_chunk(row: tuple[Any, ...]) -> Chunk:
    chunk_id, doc_id, kind, clause, version, text, valid_from, valid_to, status, severity, flags = (
        row
    )
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        kind=DocKind(kind),
        clause=clause,
        version=version,
        text=text,
        valid_from=valid_from,
        valid_to=valid_to,
        status=status,
        severity=severity,
        flags=tuple(flags or ()),
    )


class PgChunkStore:
    def __init__(self, database_url: str, dimensions: int) -> None:
        self._dimensions = dimensions
        self._lock = threading.Lock()
        self._conn = psycopg.connect(database_url, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._create_schema()

    def _create_schema(self) -> None:
        # A table created for another embedding size cannot take these vectors: drop it (and the
        # source hashes, so everything is re-ingested with the new embedder).
        existing = self._conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
        ).fetchone()
        if existing is not None and existing[0] != self._dimensions:
            self._conn.execute("DROP TABLE IF EXISTS chunks")
            self._conn.execute("DROP TABLE IF EXISTS sources")
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                seq BIGSERIAL,
                chunk_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                clause TEXT NOT NULL,
                version INT,
                text TEXT NOT NULL,
                search_text TEXT NOT NULL,
                valid_from DATE,
                valid_to DATE,
                status TEXT,
                severity TEXT,
                flags TEXT[] NOT NULL DEFAULT '{{}}',
                embedding vector({self._dimensions}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('spanish', search_text)) STORED
            )"""
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source)")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sources "
            "(source TEXT PRIMARY KEY, content_hash TEXT NOT NULL)"
        )

    def reset(self) -> None:
        """Drop all data (tests and local development)."""
        self._conn.execute("DROP TABLE IF EXISTS chunks")
        self._conn.execute("DROP TABLE IF EXISTS sources")
        self._create_schema()

    def close(self) -> None:
        self._conn.close()

    def upsert(
        self,
        source: str,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        rows = [
            (
                c.chunk_id,
                source,
                c.doc_id,
                c.kind.value,
                c.clause,
                c.version,
                c.text,
                fold(c.text),
                c.valid_from,
                c.valid_to,
                c.status,
                c.severity,
                list(c.flags),
                Vector(list(vector)),
            )
            for c, vector in zip(chunks, embeddings, strict=True)
        ]
        with self._lock, self._conn.transaction():
            self._conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            with self._conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (chunk_id, source, doc_id, kind, clause, version, text, "
                    "search_text, valid_from, valid_to, status, severity, flags, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    rows,
                )
            self._conn.execute(
                "INSERT INTO sources (source, content_hash) VALUES (%s, %s) "
                "ON CONFLICT (source) DO UPDATE SET content_hash = EXCLUDED.content_hash",
                (source, content_hash),
            )

    def delete_source(self, source: str) -> None:
        with self._lock, self._conn.transaction():
            self._conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            self._conn.execute("DELETE FROM sources WHERE source = %s", (source,))

    def sources(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT source, content_hash FROM sources").fetchall()
        return {source: digest for source, digest in rows}

    @staticmethod
    def _where(
        as_of: date | None, kinds: Collection[DocKind] | None, params: dict[str, Any]
    ) -> str:
        clauses: list[str] = []
        if as_of is not None:
            clauses.append(_VALID_ON)
            params["as_of"] = as_of
        if kinds is not None:
            clauses.append("kind = ANY(%(kinds)s)")
            params["kinds"] = [k.value for k in kinds]
        return " AND ".join(clauses) or "TRUE"

    def search_vector(
        self,
        embedding: Sequence[float],
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]:
        params: dict[str, Any] = {"q": Vector(list(embedding)), "k": k}
        where = self._where(as_of, kinds, params)
        sql = (
            f"SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS score FROM chunks "
            f"WHERE {where} ORDER BY embedding <=> %(q)s, seq LIMIT %(k)s"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [ScoredChunk(_row_to_chunk(r[:-1]), float(r[-1])) for r in rows]

    def search_text(
        self,
        query: str,
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]:
        tokens = tokenize(query)
        if not tokens:
            return []
        params: dict[str, Any] = {"tsq": " | ".join(tokens), "k": k}
        where = self._where(as_of, kinds, params)
        sql = (
            f"SELECT {_COLUMNS}, ts_rank_cd(tsv, q) AS score "
            f"FROM chunks, to_tsquery('spanish', %(tsq)s) q "
            f"WHERE tsv @@ q AND {where} ORDER BY score DESC, seq LIMIT %(k)s"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [ScoredChunk(_row_to_chunk(r[:-1]), float(r[-1])) for r in rows]

    def list_chunks(
        self,
        *,
        doc_id: str | None,
        kinds: Collection[DocKind] | None,
        as_of: date | None,
    ) -> list[Chunk]:
        params: dict[str, Any] = {}
        where = self._where(as_of, kinds, params)
        if doc_id is not None:
            where += " AND doc_id = %(doc_id)s"
            params["doc_id"] = doc_id
        sql = f"SELECT {_COLUMNS} FROM chunks WHERE {where} ORDER BY seq"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_chunk(r) for r in rows]
