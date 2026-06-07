"""CLI: run LLM annotation on comments."""

from __future__ import annotations

import argparse

from src.annotation.annotate_comments import _UNSET, annotate_batch
from src.config import LLM_CONCURRENCY
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run LLM annotation on comments")
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Hard cap on total comments to annotate this invocation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Progress log frequency (every N completions)",
    )
    parser.add_argument(
        "--run-id",
        type=int,
        default=None,
        help="Reuse an existing run id instead of creating a new one",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=LLM_CONCURRENCY,
        help="Async concurrency (semaphore size) for the google provider. "
             "Default from LLM_CONCURRENCY env (30). Set 1 to force serial.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Thread-pool size for the openai_compatible fallback path only",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Seconds to wait after each call (serial mode only)",
    )
    parser.add_argument(
        "--per-subject",
        type=int,
        default=None,
        help="Stratified-sample at most N unannotated comments per work",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Gemini thinking token budget. 0 = disable thinking (much faster + "
             "cheaper, recommended). Omit to use LLM_THINKING_BUDGET / model default.",
    )
    args = parser.parse_args()

    # Distinguish "flag not passed" (use config default) from an explicit value.
    thinking_budget = _UNSET if args.thinking_budget is None else args.thinking_budget

    n = annotate_batch(
        limit=args.limit,
        batch_size=args.batch_size,
        run_id=args.run_id,
        request_delay=args.request_delay,
        workers=args.workers,
        concurrency=args.concurrency,
        per_subject=args.per_subject,
        thinking_budget=thinking_budget,
    )
    print(f"Annotated {n} comments")


if __name__ == "__main__":
    main()
