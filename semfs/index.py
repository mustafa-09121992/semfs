"""SQLite WAL semantic document index for semfs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .embeddings import cosine_similarity, embed_local, embed_ollama

SUPPORTED_EXTS = {".md", ".txt", ".py", ".js", ".ts", ".json", ".yml", ".yaml", ".toml", ".rs", ".go", ".sh", ".html", ".css"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


@dataclass
class SemanticMatch:
    abs_path: str
    rel_path: str
    filename: str
    score: float
    preview: str

    def symlink_name(self, rank: int) -> str:
        pct = max(0, min(99, int(round(self.score * 100))))
        safe_name = self.filename.replace("/", "_")
        return f"{rank:02d}_{pct:02d}pct_{safe_name}"


class SemanticIndex:
    """SQLite (WAL mode) vector index with incremental mtime/sha256 updates."""

    def __init__(self, db_path: str | Path = "semfs.db", *, ollama_model: str = ""):
        self.db_path = str(db_path)
        self.ollama_model = ollama_model
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    abs_path TEXT PRIMARY KEY,
                    rel_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    preview TEXT NOT NULL,
                    vector_json TEXT NOT NULL
                );
                """
            )

    def _embed(self, text: str) -> list[float]:
        if self.ollama_model:
            return embed_ollama(text, model=self.ollama_model)
        return embed_local(text)

    def index_directory(self, root: str | Path, *, max_file_bytes: int = 512_000) -> dict[str, int]:
        root_path = Path(root).resolve()
        if not root_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {root_path}")

        indexed = 0
        skipped = 0
        with self._connect() as conn:
            existing = {
                r["abs_path"]: r["sha256"]
                for r in conn.execute("SELECT abs_path, sha256 FROM files").fetchall()
            }
            for p in sorted(root_path.rglob("*")):
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                try:
                    st = p.stat()
                    if st.st_size > max_file_bytes:
                        continue
                    content = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                sha = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
                abs_str = str(p)
                if existing.get(abs_str) == sha:
                    skipped += 1
                    continue

                rel = p.relative_to(root_path).as_posix()
                vec = self._embed(f"{rel} {content}")
                preview = " ".join(content.splitlines()[:4]).strip()[:200]
                conn.execute(
                    """
                    INSERT OR REPLACE INTO files (abs_path, rel_path, filename, sha256, mtime, preview, vector_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (abs_str, rel, p.name, sha, st.st_mtime, preview, json.dumps(vec)),
                )
                indexed += 1
        return {"indexed": indexed, "unchanged": skipped}

    def query(self, query_text: str, *, top_k: int = 10, min_score: float = 0.05) -> list[SemanticMatch]:
        normalized_q = query_text.replace("-", " ").replace("_", " ").strip()
        if not normalized_q:
            return []
        q_vec = self._embed(normalized_q)
        matches: list[SemanticMatch] = []

        with self._connect() as conn:
            rows = conn.execute("SELECT abs_path, rel_path, filename, preview, vector_json FROM files").fetchall()

        for r in rows:
            vec = json.loads(r["vector_json"])
            score = cosine_similarity(q_vec, vec)
            if score >= min_score:
                matches.append(
                    SemanticMatch(
                        abs_path=r["abs_path"],
                        rel_path=r["rel_path"],
                        filename=r["filename"],
                        score=score,
                        preview=r["preview"],
                    )
                )

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
