"""Initialize SQLite database."""

from __future__ import annotations

import argparse

from src.config import DB_PATH, ensure_data_dirs
from src.db import init_db
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Initialize Bangumi analyzer database")
    parser.add_argument("--db", type=str, default=str(DB_PATH), help="Database path")
    args = parser.parse_args()
    ensure_data_dirs()
    init_db()
    print(f"Database initialized at {args.db}")


if __name__ == "__main__":
    main()
