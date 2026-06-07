"""CLI: crawl Bangumi anime rank page."""

from __future__ import annotations

import argparse

from src.config import DEFAULT_SLEEP_MIN, DEFAULT_SLEEP_MAX
from src.crawler.bangumi_rank import DEFAULT_RANK_URL, crawl_rank_page
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Crawl Bangumi anime rank page")
    parser.add_argument("--url", default=DEFAULT_RANK_URL)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--sleep-min", type=float, default=DEFAULT_SLEEP_MIN)
    parser.add_argument("--sleep-max", type=float, default=DEFAULT_SLEEP_MAX)
    args = parser.parse_args()
    items = crawl_rank_page(
        url=args.url,
        limit=args.limit,
        sleep_min=args.sleep_min,
        sleep_max=args.sleep_max,
    )
    print(f"Crawled {len(items)} works")


if __name__ == "__main__":
    main()
