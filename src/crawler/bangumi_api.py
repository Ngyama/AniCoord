"""Fetch Bangumi API subject metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.config import API_RAW_DIR, BANGUMI_API_BASE_URL, ensure_data_dirs
from src.crawler.bangumi_client import BangumiClient, SkipError
from src.db import db_session, list_works_for_crawl, update_work_api, utc_now_iso

logger = logging.getLogger(__name__)


def save_api_json(subject_id: int, data: dict) -> Path:
    ensure_data_dirs()
    path = API_RAW_DIR / f"{subject_id}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def parse_api_fields(data: dict) -> dict:
    rating = data.get("rating") or {}
    return {
        "title": data.get("name"),
        "title_cn": data.get("name_cn"),
        "type": data.get("type"),
        "platform": data.get("platform"),
        "air_date": data.get("date"),
        "rating_score": rating.get("score"),
        "rating_count": rating.get("total"),
        "api_rank": data.get("rank"),
        "api_json": json.dumps(data, ensure_ascii=False),
        "tags_json": json.dumps(data.get("tags") or [], ensure_ascii=False),
        "infobox_json": json.dumps(data.get("infobox") or [], ensure_ascii=False),
        "api_fetched_at": utc_now_iso(),
    }


def fetch_subject(
    client: BangumiClient,
    subject_id: int,
) -> dict | None:
    url = f"{BANGUMI_API_BASE_URL}/v0/subjects/{subject_id}"
    try:
        data = client.get_json(url)
        save_api_json(subject_id, data)
        return data
    except SkipError:
        logger.warning("API skip for subject %s", subject_id)
        return None
    except Exception as e:
        logger.warning("API failed for subject %s: %s", subject_id, e)
        return None


def crawl_api_for_works(limit: int | None = None, sleep_min: float = 2.0, sleep_max: float = 5.0) -> int:
    success = 0
    total = 0
    with db_session() as conn:
        works = list_works_for_crawl(conn, limit=limit)
        total = len(works)
        client = BangumiClient(conn=conn, sleep_min=sleep_min, sleep_max=sleep_max)
        for work in works:
            subject_id = work["subject_id"]
            data = fetch_subject(client, subject_id)
            if data:
                fields = parse_api_fields(data)
                update_work_api(conn, subject_id, fields)
                success += 1
                logger.info("Updated API metadata for subject_id=%s", subject_id)
            conn.commit()
    logger.info("API crawl done: %d/%d succeeded", success, total)
    return success
