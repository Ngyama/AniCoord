"""CLI: aggregate annotations per work."""

from __future__ import annotations

import argparse

from src.analysis.aggregate import run_analysis_for_run
from src.db import db_session, get_latest_run_id
from src.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run work-level aggregation analysis")
    parser.add_argument("--run-id", type=int, default=None)
    args = parser.parse_args()

    with db_session() as conn:
        run_id = args.run_id or get_latest_run_id(conn)
        if run_id is None:
            print("No annotation run found. Run annotation first.")
            return
        n = run_analysis_for_run(conn, run_id)
        print(f"Analysis complete for run_id={run_id}: {n} works")


if __name__ == "__main__":
    main()
