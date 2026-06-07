"""Re-fetch one comment page and replace DB rows (encoding repair)."""

from __future__ import annotations

import argparse

from src.config import DEFAULT_SLEEP_MAX, DEFAULT_SLEEP_MIN
from src.crawler.bangumi_comments import repair_comments_page
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Re-crawl one Bangumi comments page")
    parser.add_argument("--subject-id", type=int, required=True)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--sleep-min", type=float, default=DEFAULT_SLEEP_MIN)
    parser.add_argument("--sleep-max", type=float, default=DEFAULT_SLEEP_MAX)
    args = parser.parse_args()
    deleted, inserted = repair_comments_page(
        args.subject_id,
        args.page,
        sleep_min=args.sleep_min,
        sleep_max=args.sleep_max,
    )
    print(f"Deleted {deleted}, inserted {inserted} comments for subject {args.subject_id} page {args.page}")


if __name__ == "__main__":
    main()
