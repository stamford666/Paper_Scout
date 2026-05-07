from __future__ import annotations

import sqlite3
from pathlib import Path

from .models import Paper


def init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
                last_score REAL DEFAULT 0,
                recommended INTEGER DEFAULT 0
            )
            """
        )


def filter_seen(path: Path, papers: list[Paper]) -> list[Paper]:
    init_db(path)
    with sqlite3.connect(path) as conn:
        seen = {
            row[0]
            for row in conn.execute("SELECT paper_id FROM papers WHERE recommended = 1")
        }
    return [paper for paper in papers if paper.paper_id not in seen]


def remember_candidates(path: Path, papers: list[Paper], recommended_ids: set[str]) -> None:
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.executemany(
            """
            INSERT INTO papers (paper_id, title, last_score, recommended)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                last_score = excluded.last_score,
                recommended = MAX(papers.recommended, excluded.recommended)
            """,
            [
                (
                    paper.paper_id,
                    paper.title,
                    paper.score,
                    1 if paper.paper_id in recommended_ids else 0,
                )
                for paper in papers
            ],
        )
