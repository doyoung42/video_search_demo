"""SQLite segments 테이블 CRUD."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class MetadataDB:
    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def init_schema(self) -> None:
        self._get_conn().executescript("""
            CREATE TABLE IF NOT EXISTS segments (
                segment_id   TEXT PRIMARY KEY,
                video_path   TEXT NOT NULL,
                start_ts     REAL NOT NULL,
                end_ts       REAL NOT NULL,
                top_words    TEXT,
                quality_json TEXT,
                semantic_idx INTEGER,
                quality_idx  INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_video_path ON segments(video_path);
        """)
        self._get_conn().commit()

    def insert_segment(
        self,
        segment_id: str,
        video_path: str,
        start_ts: float,
        end_ts: float,
        top_words: str,
        quality_json: str,
        semantic_idx: int,
        quality_idx: int,
    ) -> None:
        self._get_conn().execute(
            "INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?,?,?,?)",
            (segment_id, video_path, start_ts, end_ts, top_words, quality_json, semantic_idx, quality_idx),
        )
        self._get_conn().commit()

    def get_by_semantic_indices(self, indices: list[int]) -> list[sqlite3.Row]:
        if not indices:
            return []
        placeholders = ",".join("?" * len(indices))
        return self._get_conn().execute(
            f"SELECT * FROM segments WHERE semantic_idx IN ({placeholders})", indices
        ).fetchall()

    def get_by_quality_indices(self, indices: list[int]) -> list[sqlite3.Row]:
        if not indices:
            return []
        placeholders = ",".join("?" * len(indices))
        return self._get_conn().execute(
            f"SELECT * FROM segments WHERE quality_idx IN ({placeholders})", indices
        ).fetchall()

    def count_segments(self, video_path: str) -> int:
        row = self._get_conn().execute(
            "SELECT COUNT(*) FROM segments WHERE video_path=?", (video_path,)
        ).fetchone()
        return row[0] if row else 0

    def delete_segments(self, video_path: str) -> None:
        self._get_conn().execute("DELETE FROM segments WHERE video_path=?", (video_path,))
        self._get_conn().commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
