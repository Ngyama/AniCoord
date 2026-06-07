"""CLI: crawl Bangumi comments for works."""

from __future__ import annotations

import argparse

from src.config import DEFAULT_SLEEP_MIN, DEFAULT_SLEEP_MAX
from src.crawler.bangumi_comments import crawl_comments_for_all
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Crawl Bangumi comments")
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument("--limit-works", type=int, default=24)
    parser.add_argument(
        "--min-rank",
        type=int,
        default=None,
        help="Skip works with rank below this (resume from rank N)",
    )
    parser.add_argument("--sleep-min", type=float, default=DEFAULT_SLEEP_MIN)
    parser.add_argument("--sleep-max", type=float, default=DEFAULT_SLEEP_MAX)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue each work from last saved page_no in DB (502 will not abort whole work)",
    )
    parser.add_argument(
        "--fill-gaps",
        action="store_true",
        help="After each work, re-fetch any page numbers missing between 1 and MAX(page_no)",
    )
    args = parser.parse_args()
    stats = crawl_comments_for_all(
        max_pages=args.max_pages,
        limit_works=args.limit_works,
        min_rank=args.min_rank,
        sleep_min=args.sleep_min,
        sleep_max=args.sleep_max,
        resume=args.resume,
        fill_gaps=args.fill_gaps,
    )
    print(f"Done: {stats}")


if __name__ == "__main__":
    main()
