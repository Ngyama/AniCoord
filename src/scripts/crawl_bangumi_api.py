"""CLI: fetch Bangumi API metadata for works."""

from __future__ import annotations

import argparse

from src.config import DEFAULT_SLEEP_MIN, DEFAULT_SLEEP_MAX
from src.crawler.bangumi_api import crawl_api_for_works
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Crawl Bangumi API for works")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--sleep-min", type=float, default=DEFAULT_SLEEP_MIN)
    parser.add_argument("--sleep-max", type=float, default=DEFAULT_SLEEP_MAX)
    args = parser.parse_args()
    n = crawl_api_for_works(limit=args.limit, sleep_min=args.sleep_min, sleep_max=args.sleep_max)
    print(f"API metadata updated for {n} works")


if __name__ == "__main__":
    main()
