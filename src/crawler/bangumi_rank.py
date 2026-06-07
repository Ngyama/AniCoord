"""Crawl Bangumi anime rank browser page."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from src.config import BANGUMI_BASE_URL, RANK_RAW_DIR, ensure_data_dirs
from src.crawler.bangumi_client import BangumiClient, SkipError
from src.crawler.parsers import WorkRankItem, parse_top_rank_page
from src.db import db_session, upsert_work, utc_now_iso

logger = logging.getLogger(__name__)

DEFAULT_RANK_URL = f"{BANGUMI_BASE_URL}/anime/browser?sort=rank"


def save_rank_html(html: str, prefix: str = "rank_top") -> Path:
    ensure_data_dirs()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RANK_RAW_DIR / f"{prefix}_{ts}.html"
    path.write_text(html, encoding="utf-8")
    return path


def crawl_rank_page(
    url: str = DEFAULT_RANK_URL,
    limit: int = 24,
    sleep_min: float = 2.0,
    sleep_max: float = 5.0,
) -> list[WorkRankItem]:
    with db_session() as conn:
        client = BangumiClient(conn=conn, sleep_min=sleep_min, sleep_max=sleep_max)
        try:
            html = client.get_html(url)
        except SkipError:
            logger.error("Rank page blocked, aborting")
            raise

        raw_path = save_rank_html(html)
        logger.info("Saved rank HTML to %s", raw_path)

        items = parse_top_rank_page(html, base_url=BANGUMI_BASE_URL)[:limit]
        now = utc_now_iso()

        for item in items:
            comments_url = f"{BANGUMI_BASE_URL}/subject/{item.subject_id}/comments"
            upsert_work(
                conn,
                {
                    "subject_id": item.subject_id,
                    "rank": item.rank,
                    "title_cn": item.title_cn,
                    "title": item.title_cn,
                    "title_original": item.title_original,
                    "summary_line": item.summary_line,
                    "rating_score": item.rating_score,
                    "rating_count": item.rating_count,
                    "subject_url": item.subject_url,
                    "comments_url": comments_url,
                    "crawled_from_rank_url": url,
                    "crawled_at": now,
                },
            )
            logger.info("Upserted work subject_id=%s rank=%s", item.subject_id, item.rank)

        logger.info("Crawled %d works from rank page", len(items))
        return items
