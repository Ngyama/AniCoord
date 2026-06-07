"""Library functions for batch comment annotation.

Two execution paths:

* ``_run_async`` -- true asyncio high-concurrency path for the google provider,
  built on ``client.aio.models.generate_content`` + ``asyncio.Semaphore``.
  This is the default and recommended path.
* serial / thread path -- fallback for the openai_compatible provider or when
  ``concurrency <= 1`` is requested.

DB writes always happen in the single driving coroutine/thread (SQLite is not
safe for concurrent writers), while network calls fan out concurrently.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from src.annotation.llm_client import _UNSET, LLMClient
from src.annotation.prompt import PROMPT_VERSION
from src.db import (
    create_annotation_run,
    db_session,
    finish_annotation_run,
    insert_comment_annotation,
    list_unannotated_comments,
    list_unannotated_comments_per_subject,
)

logger = logging.getLogger(__name__)


def _log_progress(done: int, total: int, ok: int, fail: int, start: float) -> None:
    elapsed = time.time() - start
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    logger.info(
        "Annotated %d/%d (ok=%d fail=%d) %.2f/s elapsed=%.0fs eta=%.0fs",
        done, total, ok, fail, rate, elapsed, eta,
    )


def _store(conn, run_id: int, row, parsed: dict[str, Any], raw: str) -> None:
    insert_comment_annotation(
        conn,
        {
            "comment_id": row["id"],
            "run_id": run_id,
            "raw_json": raw,
            **parsed,
        },
    )
    conn.commit()


async def _run_async(
    comments: list,
    run_id: int,
    client: LLMClient,
    conn,
    concurrency: int,
    batch_size: int,
) -> int:
    """High-concurrency annotation via asyncio + Semaphore.

    Network requests fan out (bounded by ``concurrency``); JSON parse errors are
    caught per comment and skipped (never crash the whole run); DB writes are
    serialized in this driving coroutine.
    """
    semaphore = asyncio.Semaphore(concurrency)
    total = len(comments)
    ok = 0
    fail = 0
    done = 0
    start = time.time()

    async def worker(row):
        async with semaphore:
            try:
                parsed, raw = await client.annotate_async(row["text"])
                return row, parsed, raw
            except Exception as e:  # parse + API errors both land here -> skip 1
                logger.error("Annotation failed comment_id=%s: %s", row["id"], str(e)[:200])
                return row, None, None

    tasks = [asyncio.create_task(worker(row)) for row in comments]

    for fut in asyncio.as_completed(tasks):
        row, parsed, raw = await fut
        done += 1
        if parsed is not None:
            try:
                _store(conn, run_id, row, parsed, raw)
                ok += 1
            except Exception as e:
                fail += 1
                logger.error("DB insert failed comment_id=%s: %s", row["id"], e)
        else:
            fail += 1
        if done % batch_size == 0:
            _log_progress(done, total, ok, fail, start)

    _log_progress(total, total, ok, fail, start)
    return ok


def _run_threads(
    comments: list,
    run_id: int,
    client: LLMClient,
    conn,
    workers: int,
    batch_size: int,
) -> int:
    """Thread-pool fallback (openai_compatible provider)."""
    total = len(comments)
    ok = 0
    fail = 0
    done = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(client.annotate, row["text"]): row for row in comments}
        for fut in as_completed(futures):
            row = futures[fut]
            done += 1
            try:
                parsed, raw = fut.result()
                _store(conn, run_id, row, parsed, raw)
                ok += 1
            except Exception as e:
                fail += 1
                logger.error("Annotation failed comment_id=%s: %s", row["id"], str(e)[:200])
            if done % batch_size == 0:
                _log_progress(done, total, ok, fail, start)

    _log_progress(total, total, ok, fail, start)
    return ok


def _run_serial(
    comments: list,
    run_id: int,
    client: LLMClient,
    conn,
    batch_size: int,
    request_delay: float,
) -> int:
    total = len(comments)
    ok = 0
    fail = 0
    start = time.time()

    for i, row in enumerate(comments):
        try:
            parsed, raw = client.annotate(row["text"])
            _store(conn, run_id, row, parsed, raw)
            ok += 1
        except Exception as e:
            fail += 1
            logger.error("Annotation failed comment_id=%s: %s", row["id"], str(e)[:200])
        if (i + 1) % batch_size == 0:
            _log_progress(i + 1, total, ok, fail, start)
        if request_delay > 0:
            time.sleep(request_delay)

    _log_progress(total, total, ok, fail, start)
    return ok


def annotate_batch(
    limit: int = 1000,
    batch_size: int = 50,
    run_id: Optional[int] = None,
    model_name: Optional[str] = None,
    request_delay: float = 0.0,
    workers: int = 1,
    concurrency: Optional[int] = None,
    per_subject: Optional[int] = None,
    thinking_budget: Any = _UNSET,
) -> int:
    """Annotate comments with the LLM.

    Args:
        limit: hard cap on total comments processed this call.
        batch_size: progress-log frequency (every N completions).
        run_id: reuse an existing run (skip comments it already annotated).
        model_name: override the model name written into the run header.
        request_delay: serial-mode only delay between calls (seconds).
        workers: thread-pool size for the openai_compatible fallback path.
        concurrency: asyncio semaphore size for the google async path.
            When > 1 (and provider == google) the async path is used.
        per_subject: stratified-sample at most N unannotated comments per work.
        thinking_budget: pass-through to LLMClient (0 disables thinking -> faster).
    """
    client = LLMClient(thinking_budget=thinking_budget)
    model = model_name or client.model

    with db_session() as conn:
        if run_id is None:
            run_id = create_annotation_run(
                conn, model_name=model, prompt_version=PROMPT_VERSION
            )
            logger.info(
                "Created annotation run id=%s model=%s prompt_version=%s",
                run_id, model, PROMPT_VERSION,
            )

        if per_subject is not None:
            comments = list_unannotated_comments_per_subject(
                conn, run_id, per_subject=per_subject, limit=limit
            )
            logger.info(
                "Sampled %d unannotated comments (per_subject=%d)",
                len(comments), per_subject,
            )
        else:
            comments = list_unannotated_comments(conn, run_id, limit=limit)
            logger.info("Found %d unannotated comments", len(comments))

        if not comments:
            finish_annotation_run(conn, run_id)
            return 0

        use_async = (
            client.provider == "google"
            and concurrency is not None
            and concurrency > 1
        )

        if use_async:
            logger.info(
                "Async annotation: %d comments, concurrency=%d, thinking_budget=%s",
                len(comments), concurrency, client.thinking_budget,
            )
            ok = asyncio.run(
                _run_async(comments, run_id, client, conn, concurrency, batch_size)
            )
        elif workers > 1:
            logger.info("Thread annotation: %d comments, workers=%d", len(comments), workers)
            ok = _run_threads(comments, run_id, client, conn, workers, batch_size)
        else:
            logger.info("Serial annotation: %d comments", len(comments))
            ok = _run_serial(comments, run_id, client, conn, batch_size, request_delay)

        finish_annotation_run(conn, run_id)

    return ok
