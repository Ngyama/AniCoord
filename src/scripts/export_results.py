"""CLI: export analysis results to CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Export work_analysis to CSV")
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    ensure_data_dirs()

    with db_session() as conn:
        run_id = args.run_id or get_latest_run_id(conn)
        if run_id is None:
            print("No run found")
            return
        rows = conn.execute(
            """
            SELECT w.subject_id, w.rank, w.title_cn, w.rating_score,
                   wa.*
            FROM work_analysis wa
            JOIN works w ON w.id = wa.work_id
            WHERE wa.run_id = ?
            ORDER BY w.rank IS NULL, w.rank ASC
            """,
            (run_id,),
        ).fetchall()
        if not rows:
            print("No analysis rows")
            return
        out = Path(args.output) if args.output else EXPORTS_DIR / f"work_analysis_run{run_id}.csv"
        fieldnames = rows[0].keys()
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))
        print(f"Exported to {out}")


if __name__ == "__main__":
    main()
