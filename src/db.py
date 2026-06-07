"""SQLite database schema and helpers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

from src.config import DB_PATH, ensure_data_dirs

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS works (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_site TEXT NOT NULL DEFAULT 'bangumi',
    subject_id INTEGER NOT NULL UNIQUE,
    rank INTEGER,
    title TEXT,
    title_cn TEXT,
    title_original TEXT,
    summary_line TEXT,
    type INTEGER,
    platform TEXT,
    air_date TEXT,
    rating_score REAL,
    rating_count INTEGER,
    api_rank INTEGER,
    api_json TEXT,
    tags_json TEXT,
    infobox_json TEXT,
    subject_url TEXT,
    comments_url TEXT,
    crawled_from_rank_url TEXT,
    api_fetched_at TEXT,
    crawled_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_site TEXT NOT NULL DEFAULT 'bangumi',
    source_comment_id TEXT,
    subject_id INTEGER NOT NULL,
    work_id INTEGER,
    user_name TEXT,
    user_id TEXT,
    user_rating REAL,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL UNIQUE,
    page_no INTEGER,
    source_url TEXT,
    created_at_text TEXT,
    crawled_at TEXT,
    raw_html TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(work_id) REFERENCES works(id)
);

CREATE TABLE IF NOT EXISTS crawl_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_site TEXT DEFAULT 'bangumi',
    url TEXT,
    request_type TEXT,
    status_code INTEGER,
    success INTEGER,
    error_message TEXT,
    retry_count INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_annotation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT,
    prompt_version TEXT,
    schema_version TEXT,
    started_at TEXT,
    finished_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS comment_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    comment_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL,
    x REAL,
    y REAL,
    specificity REAL,
    reasoning REAL,
    emotional_intensity REAL,
    identity_score REAL,
    confidence REAL,
    quadrant TEXT,
    short_reason TEXT,
    raw_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(comment_id) REFERENCES comments(id),
    FOREIGN KEY(run_id) REFERENCES llm_annotation_runs(id)
);

CREATE TABLE IF NOT EXISTS work_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL,
    total_comments INTEGER,
    mean_x REAL,
    mean_y REAL,
    mean_specificity REAL,
    mean_reasoning REAL,
    mean_emotional_intensity REAL,
    mean_identity_score REAL,
    internal_analytical_ratio REAL,
    internal_emotional_ratio REAL,
    external_analytical_ratio REAL,
    external_emotional_ratio REAL,
    mixed_ratio REAL,
    unclear_ratio REAL,
    comment_homogeneity REAL,
    score_reliability_index REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(work_id) REFERENCES works(id),
    FOREIGN KEY(run_id) REFERENCES llm_annotation_runs(id)
);

CREATE TABLE IF NOT EXISTS gold_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    comment_id INTEGER NOT NULL UNIQUE,
    source_run_id INTEGER,
    x REAL,
    y REAL,
    specificity REAL,
    reasoning REAL,
    emotional_intensity REAL,
    identity_score REAL,
    quadrant TEXT,
    verdict TEXT,
    note TEXT,
    annotator TEXT DEFAULT 'human',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(comment_id) REFERENCES comments(id)
);

CREATE INDEX IF NOT EXISTS idx_comments_subject_id ON comments(subject_id);
CREATE INDEX IF NOT EXISTS idx_comment_annotations_comment_run ON comment_annotations(comment_id, run_id);
CREATE INDEX IF NOT EXISTS idx_work_analysis_work_run ON work_analysis(work_id, run_id);
CREATE INDEX IF NOT EXISTS idx_gold_annotations_comment ON gold_annotations(comment_id);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    ensure_data_dirs()
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def log_crawl(
    conn: sqlite3.Connection,
    *,
    url: str,
    request_type: str,
    status_code: Optional[int],
    success: bool,
    error_message: Optional[str] = None,
    retry_count: int = 0,
    source_site: str = "bangumi",
) -> None:
    conn.execute(
        """
        INSERT INTO crawl_logs (source_site, url, request_type, status_code, success, error_message, retry_count)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (source_site, url, request_type, status_code, 1 if success else 0, error_message, retry_count),
    )


def upsert_work(conn: sqlite3.Connection, data: dict[str, Any]) -> int:
    """Insert or update work by subject_id. Returns work id."""
    now = utc_now_iso()
    subject_id = data["subject_id"]
    row = conn.execute("SELECT id FROM works WHERE subject_id = ?", (subject_id,)).fetchone()
    fields = [
        "source_site", "subject_id", "rank", "title", "title_cn", "title_original",
        "summary_line", "type", "platform", "air_date", "rating_score", "rating_count",
        "api_rank", "api_json", "tags_json", "infobox_json", "subject_url", "comments_url",
        "crawled_from_rank_url", "api_fetched_at", "crawled_at",
    ]
    values = {f: data.get(f) for f in fields}
    values["source_site"] = values.get("source_site") or "bangumi"

    if row:
        work_id = row["id"]
        set_clause = ", ".join(f"{f} = ?" for f in fields if values.get(f) is not None)
        if set_clause:
            params = [values[f] for f in fields if values.get(f) is not None]
            params.append(now)
            params.append(work_id)
            conn.execute(
                f"UPDATE works SET {set_clause}, updated_at = ? WHERE id = ?",
                params,
            )
        return work_id

    cols = ["source_site", "subject_id"] + [f for f in fields[2:] if values.get(f) is not None]
    placeholders = ", ".join("?" * len(cols))
    insert_vals = [values[c] for c in cols]
    cur = conn.execute(
        f"INSERT INTO works ({', '.join(cols)}, created_at, updated_at) VALUES ({placeholders}, ?, ?)",
        insert_vals + [now, now],
    )
    return cur.lastrowid


def update_work_api(conn: sqlite3.Connection, subject_id: int, data: dict[str, Any]) -> None:
    now = utc_now_iso()
    fields = [
        "title", "title_cn", "type", "platform", "air_date", "rating_score", "rating_count",
        "api_rank", "api_json", "tags_json", "infobox_json", "api_fetched_at",
    ]
    set_parts = []
    params: list[Any] = []
    for f in fields:
        if f in data and data[f] is not None:
            set_parts.append(f"{f} = ?")
            val = data[f]
            if isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False)
            params.append(val)
    if not set_parts:
        return
    params.extend([now, subject_id])
    conn.execute(
        f"UPDATE works SET {', '.join(set_parts)}, updated_at = ? WHERE subject_id = ?",
        params,
    )


def get_work_id(conn: sqlite3.Connection, subject_id: int) -> Optional[int]:
    row = conn.execute("SELECT id FROM works WHERE subject_id = ?", (subject_id,)).fetchone()
    return row["id"] if row else None


def get_max_comment_page(conn: sqlite3.Connection, subject_id: int) -> int:
    row = conn.execute(
        "SELECT MAX(page_no) FROM comments WHERE subject_id = ?",
        (subject_id,),
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def list_missing_comment_pages(conn: sqlite3.Connection, subject_id: int) -> list[int]:
    """Pages in [1, MAX(page_no)] that have no row in comments for this subject."""
    rows = conn.execute(
        "SELECT DISTINCT page_no FROM comments WHERE subject_id = ? AND page_no IS NOT NULL",
        (subject_id,),
    ).fetchall()
    pages = {int(r[0]) for r in rows}
    if not pages:
        return []
    max_p = max(pages)
    return sorted(p for p in range(1, max_p + 1) if p not in pages)


def insert_comment_ignore_dup(conn: sqlite3.Connection, data: dict[str, Any]) -> bool:
    """Insert comment; return True if inserted, False if duplicate."""
    now = utc_now_iso()
    try:
        conn.execute(
            """
            INSERT INTO comments (
                source_site, source_comment_id, subject_id, work_id, user_name, user_id,
                user_rating, text, text_hash, page_no, source_url, created_at_text,
                crawled_at, raw_html, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data.get("source_site", "bangumi"),
                data.get("source_comment_id"),
                data["subject_id"],
                data.get("work_id"),
                data.get("user_name"),
                data.get("user_id"),
                data.get("user_rating"),
                data["text"],
                data["text_hash"],
                data.get("page_no"),
                data.get("source_url"),
                data.get("created_at_text"),
                data.get("crawled_at", now),
                data.get("raw_html"),
                now,
                now,
            ),
        )
        return True
    except sqlite3.IntegrityError:
        return False


def list_works_for_crawl(
    conn: sqlite3.Connection,
    limit: Optional[int] = None,
    min_rank: Optional[int] = None,
) -> list[sqlite3.Row]:
    sql = "SELECT * FROM works WHERE subject_id IS NOT NULL"
    params: list[Any] = []
    if min_rank is not None:
        sql += " AND rank >= ?"
        params.append(int(min_rank))
    sql += " ORDER BY rank IS NULL, rank ASC, subject_id ASC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql, params).fetchall()


def list_unannotated_comments(
    conn: sqlite3.Connection, run_id: int, limit: int = 1000
) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.* FROM comments c
        LEFT JOIN comment_annotations ca ON c.id = ca.comment_id AND ca.run_id = ?
        WHERE ca.id IS NULL
        ORDER BY c.id ASC
        LIMIT ?
        """,
        (run_id, limit),
    ).fetchall()


def list_unannotated_comments_per_subject(
    conn: sqlite3.Connection,
    run_id: int,
    per_subject: int = 500,
    limit: Optional[int] = None,
    seed: int = 42,
) -> list[sqlite3.Row]:
    """Stratified random sample: up to ``per_subject`` unannotated comments per work.

    Iterates works ordered by rank. Sampling is deterministic given the same ``seed``
    so reruns after a crash pick the same comments.
    """
    import random as _random

    rng = _random.Random(seed)
    subjects = [
        r[0]
        for r in conn.execute(
            "SELECT subject_id FROM works ORDER BY rank IS NULL, rank ASC, subject_id ASC"
        ).fetchall()
    ]

    result: list[sqlite3.Row] = []
    for sid in subjects:
        rows = conn.execute(
            """
            SELECT c.* FROM comments c
            LEFT JOIN comment_annotations ca ON c.id = ca.comment_id AND ca.run_id = ?
            WHERE ca.id IS NULL AND c.subject_id = ?
            """,
            (run_id, sid),
        ).fetchall()
        if len(rows) > per_subject:
            rows = rng.sample(rows, per_subject)
        result.extend(rows)
        if limit is not None and len(result) >= limit:
            return result[:limit]
    return result


def create_annotation_run(
    conn: sqlite3.Connection,
    model_name: str,
    prompt_version: str = "v1",
    schema_version: str = "v1",
    notes: Optional[str] = None,
) -> int:
    now = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO llm_annotation_runs (model_name, prompt_version, schema_version, started_at, notes)
        VALUES (?, ?, ?, ?, ?)
        """,
        (model_name, prompt_version, schema_version, now, notes),
    )
    return cur.lastrowid


def finish_annotation_run(conn: sqlite3.Connection, run_id: int) -> None:
    conn.execute(
        "UPDATE llm_annotation_runs SET finished_at = ? WHERE id = ?",
        (utc_now_iso(), run_id),
    )


def insert_comment_annotation(conn: sqlite3.Connection, data: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO comment_annotations (
            comment_id, run_id, x, y, specificity, reasoning, emotional_intensity,
            identity_score, confidence, quadrant, short_reason, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["comment_id"],
            data["run_id"],
            data.get("x"),
            data.get("y"),
            data.get("specificity"),
            data.get("reasoning"),
            data.get("emotional_intensity"),
            data.get("identity_score"),
            data.get("confidence"),
            data.get("quadrant"),
            data.get("short_reason"),
            data.get("raw_json"),
        ),
    )


def get_latest_run_id(conn: sqlite3.Connection) -> Optional[int]:
    row = conn.execute(
        "SELECT id FROM llm_annotation_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return row["id"] if row else None


def get_gold_comment_ids(conn: sqlite3.Connection) -> set[int]:
    """Comment ids that already have a human gold label."""
    return {
        r["comment_id"]
        for r in conn.execute("SELECT comment_id FROM gold_annotations").fetchall()
    }


def count_gold_annotations(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM gold_annotations").fetchone()[0]


def upsert_gold_annotation(conn: sqlite3.Connection, data: dict[str, Any]) -> None:
    """Insert or replace a gold label for a comment (unique by comment_id)."""
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO gold_annotations (
            comment_id, source_run_id, x, y, specificity, reasoning,
            emotional_intensity, identity_score, quadrant, verdict, note,
            annotator, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(comment_id) DO UPDATE SET
            source_run_id=excluded.source_run_id,
            x=excluded.x, y=excluded.y, specificity=excluded.specificity,
            reasoning=excluded.reasoning, emotional_intensity=excluded.emotional_intensity,
            identity_score=excluded.identity_score, quadrant=excluded.quadrant,
            verdict=excluded.verdict, note=excluded.note, annotator=excluded.annotator,
            updated_at=excluded.updated_at
        """,
        (
            data["comment_id"],
            data.get("source_run_id"),
            data.get("x"),
            data.get("y"),
            data.get("specificity"),
            data.get("reasoning"),
            data.get("emotional_intensity"),
            data.get("identity_score"),
            data.get("quadrant"),
            data.get("verdict"),
            data.get("note"),
            data.get("annotator", "human"),
            now,
            now,
        ),
    )


def list_gold_candidates(
    conn: sqlite3.Connection,
    run_id: int,
    per_subject: int = 12,
    limit: Optional[int] = None,
    seed: int = 7,
    exclude_ids: Optional[set[int]] = None,
) -> list[sqlite3.Row]:
    """Stratified sample of annotated comments for gold review.

    Picks up to ``per_subject`` comments per work from the given run, skipping
    any comment already in ``exclude_ids`` (e.g. already gold-labeled). Sampling
    is deterministic for a given seed so reruns resume on the same pool.
    """
    import random as _random

    rng = _random.Random(seed)
    exclude = exclude_ids or set()
    subjects = [
        r[0]
        for r in conn.execute(
            "SELECT subject_id FROM works ORDER BY rank IS NULL, rank ASC, subject_id ASC"
        ).fetchall()
    ]

    result: list[sqlite3.Row] = []
    for sid in subjects:
        rows = conn.execute(
            """
            SELECT c.id AS comment_id, c.subject_id, c.text,
                   w.rank AS work_rank, w.title_cn,
                   ca.x, ca.y, ca.specificity, ca.reasoning,
                   ca.emotional_intensity, ca.identity_score,
                   ca.quadrant, ca.confidence, ca.short_reason
            FROM comment_annotations ca
            JOIN comments c ON c.id = ca.comment_id
            LEFT JOIN works w ON w.subject_id = c.subject_id
            WHERE ca.run_id = ? AND c.subject_id = ?
            """,
            (run_id, sid),
        ).fetchall()
        rows = [r for r in rows if r["comment_id"] not in exclude]
        if len(rows) > per_subject:
            rows = rng.sample(rows, per_subject)
        result.extend(rows)

    rng.shuffle(result)
    if limit is not None:
        return result[:limit]
    return result


def insert_work_analysis(conn: sqlite3.Connection, data: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO work_analysis (
            work_id, run_id, total_comments, mean_x, mean_y, mean_specificity,
            mean_reasoning, mean_emotional_intensity, mean_identity_score,
            internal_analytical_ratio, internal_emotional_ratio, external_analytical_ratio,
            external_emotional_ratio, mixed_ratio, unclear_ratio, comment_homogeneity,
            score_reliability_index
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["work_id"],
            data["run_id"],
            data.get("total_comments"),
            data.get("mean_x"),
            data.get("mean_y"),
            data.get("mean_specificity"),
            data.get("mean_reasoning"),
            data.get("mean_emotional_intensity"),
            data.get("mean_identity_score"),
            data.get("internal_analytical_ratio"),
            data.get("internal_emotional_ratio"),
            data.get("external_analytical_ratio"),
            data.get("external_emotional_ratio"),
            data.get("mixed_ratio"),
            data.get("unclear_ratio"),
            data.get("comment_homogeneity"),
            data.get("score_reliability_index"),
        ),
    )
