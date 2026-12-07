"""Zero-dependency SQLite FTS5 lexical memory baseline adapter.

Indexes every non-empty ingested event into an in-memory SQLite ``fts5`` table
(``tokenize='unicode61'``) and retrieves the top ``k`` passages using BM25
ranking, breaking ties toward newer records (``rowid DESC``).
Standard library only.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)


def _fts5_query(query: str) -> str:
    """Build a safe OR query from quoted Unicode tokens extracted from ``query``."""
    raw_tokens = re.findall(r"\w+", query, flags=re.UNICODE)
    if not raw_tokens:
        return ""
    filtered = [tok for tok in raw_tokens if tok.lower() not in _STOPWORDS]
    tokens = filtered or raw_tokens
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower not in seen:
            seen.add(lower)
            escaped = tok.replace('"', '""')
            unique.append(f'"{escaped}"')
    return " OR ".join(unique)


class SqliteFts5Adapter:
    """Local zero-LLM SQLite FTS5 + BM25 retrieval arm."""

    name = "sqlite_fts5"
    version = "0.1.0"
    mode = "live"
    deviations: list[str] = []
    limits = {
        "sqlite_version": sqlite3.sqlite_version,
        "tokenizer": "unicode61",
        "ranking": "bm25",
    }
    license = "Apache-2.0 (adapter); Public-Domain (SQLite)"

    def __init__(self) -> None:
        self._conn: sqlite3.Connection | None = None
        self.reset()

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(":memory:")
            self._conn.execute(
                "CREATE VIRTUAL TABLE docs USING fts5(content, tokenize='unicode61')"
            )
        return self._conn

    def reset(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._ensure_conn()

    def ingest(self, events: list[dict[str, Any]]) -> None:
        conn = self._ensure_conn()
        rows = [
            (text,)
            for ev in events
            if (text := str(ev.get("content", "")).strip())
        ]
        if rows:
            conn.executemany("INSERT INTO docs(content) VALUES (?)", rows)
            conn.commit()

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if top_k <= 0:
            return []
        conn = self._ensure_conn()
        fts_expr = _fts5_query(query)
        rows: list[tuple[str]] = []
        if fts_expr:
            rows = conn.execute(
                "SELECT content FROM docs WHERE docs MATCH ? "
                "ORDER BY bm25(docs) ASC, rowid DESC LIMIT ?",
                (fts_expr, top_k),
            ).fetchall()
        if not rows:
            rows = conn.execute(
                "SELECT content FROM docs ORDER BY rowid DESC LIMIT ?",
                (top_k,),
            ).fetchall()
        return [row[0] for row in rows]

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": "sqlite3_fts5",
            "sqlite_version": sqlite3.sqlite_version,
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
