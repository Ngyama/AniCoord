"""Crawl Bangumi subject comment pages."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import BANGUMI_BASE_URL, COMMENTS_RAW_DIR, ensure_data_dirs
from src.crawler.bangumi_client import BangumiClient, SkipError
from src.crawler.parsers import make_text_hash, parse_comments_page
from src.db import (
    db_session,
    get_max_comment_page,
    get_work_id,
    insert_comment_ignore_dup,
    list_missing_comment_pages,
    list_works_for_crawl,
    utc_now_iso,
)

logger = logging.getLogger(__name__)


def comment_page_url(subject_id: int, page: int) -> str:
    base = f"{BANGUMI_BASE_URL}/subject/{subject_id}/comments"
    if page <= 1:
        return base
    return f"{base}?page={page}"


def save_comment_html(subject_id: int, page_no: int, html: str) -> Path:
    ensure_data_dirs()
    d = COMMENTS_RAW_DIR / str(subject_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"page_{page_no}.html"
    path.write_text(html, encoding="utf-8")
    return path


def _is_transient_http_error(exc: Exception) -> bool:
    if isinstance(exc, SkipError):
        return False
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) in (500, 502, 503, 504, 408):
        return True
    msg = str(exc).lower()
    return any(s in msg for s in ("502", "503", "504", "500", "timeout", "connection", "bad gateway"))


def crawl_comments_for_subject(
    conn,
    client: BangumiClient,
    subject_id: int,
    max_pages: int = 5,
    resume: bool = False,
    max_consecutive_fetch_failures: int = 8,
) -> tuple[int, int]:
    """Returns (inserted_count, total_parsed)."""
    work_id = get_work_id(conn, subject_id)
    inserted = 0
    total_parsed = 0
    now = utc_now_iso()
    start_page = 1
    if resume:
        last = get_max_comment_page(conn, subject_id)
        if last > 0:
            start_page = last + 1
            logger.info("Resume subject %s from page %s (last saved page %s)", subject_id, start_page, last)

    end_page = start_page + max_pages - 1 if max_pages > 0 else max_pages
    if max_pages >= 9999:
        end_page = 999999

    consecutive_fetch_failures = 0

    for page in range(start_page, end_page + 1):
        url = comment_page_url(subject_id, page)
        try:
            html = client.get_html(url)
        except SkipError:
            logger.warning("Comments blocked for subject %s page %s", subject_id, page)
            break
        except Exception as e:
            if _is_transient_http_error(e):
                consecutive_fetch_failures += 1
                logger.warning(
                    "Transient error subject %s page %s (%d consecutive), skip page and continue: %s",
                    subject_id, page, consecutive_fetch_failures, e,
                )
                if consecutive_fetch_failures >= max_consecutive_fetch_failures:
                    logger.warning(
                        "Too many consecutive fetch failures for subject %s, stopping work",
                        subject_id,
                    )
                    break
                continue
            logger.warning("Comments fetch failed subject %s page %s: %s", subject_id, page, e)
            break

        consecutive_fetch_failures = 0
        save_comment_html(subject_id, page, html)
        items = parse_comments_page(html, subject_id, page, url)
        if not items:
            logger.info("No comments on page %s for subject %s, stopping", page, subject_id)
            break

        total_parsed += len(items)
        for item in items:
            text_hash = make_text_hash(
                "bangumi", subject_id, item.user_name, item.text, item.created_at_text
            )
            ok = insert_comment_ignore_dup(
                conn,
                {
                    "source_site": "bangumi",
                    "source_comment_id": item.source_comment_id,
                    "subject_id": subject_id,
                    "work_id": work_id,
                    "user_name": item.user_name,
                    "user_id": item.user_id,
                    "user_rating": item.user_rating,
                    "text": item.text,
                    "text_hash": text_hash,
                    "page_no": item.page_no,
                    "source_url": item.source_url,
                    "created_at_text": item.created_at_text,
                    "crawled_at": now,
                    "raw_html": item.raw_html,
                },
            )
            if ok:
                inserted += 1

        conn.commit()
        logger.info(
            "Subject %s page %s: parsed %d, inserted %d new (committed)",
            subject_id, page, len(items), inserted,
        )

    return inserted, total_parsed


def repair_comments_page(
    subject_id: int,
    page_no: int,
    sleep_min: float = 2.0,
    sleep_max: float = 5.0,
) -> tuple[int, int]:
    """Delete and re-crawl one comment page (e.g. after encoding fix)."""
    deleted = 0
    with db_session() as conn:
        cur = conn.execute(
            "DELETE FROM comments WHERE subject_id = ? AND page_no = ?",
            (subject_id, page_no),
        )
        deleted = cur.rowcount
        client = BangumiClient(conn=conn, sleep_min=sleep_min, sleep_max=sleep_max)
        work_id = get_work_id(conn, subject_id)
        url = comment_page_url(subject_id, page_no)
        html = client.get_html(url)
        save_comment_html(subject_id, page_no, html)
        items = parse_comments_page(html, subject_id, page_no, url)
        now = utc_now_iso()
        inserted = 0
        for item in items:
            text_hash = make_text_hash(
                "bangumi", subject_id, item.user_name, item.text, item.created_at_text
            )
            if insert_comment_ignore_dup(
                conn,
                {
                    "source_site": "bangumi",
                    "source_comment_id": item.source_comment_id,
                    "subject_id": subject_id,
                    "work_id": work_id,
                    "user_name": item.user_name,
                    "user_id": item.user_id,
                    "user_rating": item.user_rating,
                    "text": item.text,
                    "text_hash": text_hash,
                    "page_no": item.page_no,
                    "source_url": item.source_url,
                    "created_at_text": item.created_at_text,
                    "crawled_at": now,
                    "raw_html": item.raw_html,
                },
            ):
                inserted += 1
        logger.info(
            "Repaired subject %s page %s: deleted %d, inserted %d",
            subject_id, page_no, deleted, inserted,
        )
        return deleted, inserted


def _insert_one(conn, subject_id: int, work_id, page_no: int, url: str, item, now: str) -> bool:
    text_hash = make_text_hash(
        "bangumi", subject_id, item.user_name, item.text, item.created_at_text
    )
    return insert_comment_ignore_dup(
        conn,
        {
            "source_site": "bangumi",
            "source_comment_id": item.source_comment_id,
            "subject_id": subject_id,
            "work_id": work_id,
            "user_name": item.user_name,
            "user_id": item.user_id,
            "user_rating": item.user_rating,
            "text": item.text,
            "text_hash": text_hash,
            "page_no": page_no,
            "source_url": url,
            "created_at_text": item.created_at_text,
            "crawled_at": now,
            "raw_html": item.raw_html,
        },
    )


def fill_missing_pages_for_subject(
    conn,
    client: BangumiClient,
    subject_id: int,
) -> tuple[int, int]:
    """Re-fetch pages that are missing in DB between 1 and MAX(page_no)."""
    pages = list_missing_comment_pages(conn, subject_id)
    if not pages:
        return 0, 0
    logger.info("Subject %s has %d missing pages: %s", subject_id, len(pages), pages[:10])
    work_id = get_work_id(conn, subject_id)
    now = utc_now_iso()
    inserted = 0
    fetched = 0
    for page in pages:
        url = comment_page_url(subject_id, page)
        try:
            html = client.get_html(url)
        except SkipError:
            logger.warning("Fill blocked subject %s page %s", subject_id, page)
            continue
        except Exception as e:
            logger.warning("Fill failed subject %s page %s: %s", subject_id, page, e)
            continue
        fetched += 1
        save_comment_html(subject_id, page, html)
        items = parse_comments_page(html, subject_id, page, url)
        for item in items:
            if _insert_one(conn, subject_id, work_id, page, url, item, now):
                inserted += 1
        conn.commit()
        logger.info("Fill subject %s page %s: parsed %d, inserted %d", subject_id, page, len(items), inserted)
    return fetched, inserted


def crawl_comments_for_all(
    max_pages: int = 5,
    limit_works: int | None = None,
    min_rank: int | None = None,
    sleep_min: float = 2.0,
    sleep_max: float = 5.0,
    resume: bool = False,
    fill_gaps: bool = False,
) -> dict[str, int]:
    stats = {"works": 0, "inserted": 0, "parsed": 0, "filled_pages": 0, "filled_inserted": 0}
    with db_session() as conn:
        works = list_works_for_crawl(conn, limit=limit_works, min_rank=min_rank)
        client = BangumiClient(conn=conn, sleep_min=sleep_min, sleep_max=sleep_max)
        for work in works:
            sid = work["subject_id"]
            ins, parsed = crawl_comments_for_subject(
                conn, client, sid, max_pages=max_pages, resume=resume,
            )
            if fill_gaps:
                f_pages, f_inserted = fill_missing_pages_for_subject(conn, client, sid)
                stats["filled_pages"] += f_pages
                stats["filled_inserted"] += f_inserted
            stats["works"] += 1
            stats["inserted"] += ins
            stats["parsed"] += parsed
            conn.commit()
            logger.info("Finished subject %s: %d new / %d parsed (committed)", sid, ins, parsed)
    return stats
