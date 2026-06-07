"""Scatter plot: single work comment 2D distribution."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id
from src.visualization.fonts import setup_chinese_font


def plot_scatter(subject_id: int, run_id: int | None = None, output: Path | None = None) -> Path:
    setup_chinese_font()
    ensure_data_dirs()

    with db_session() as conn:
        run_id = run_id or get_latest_run_id(conn)
        if run_id is None:
            raise ValueError("No annotation run found")

        work = conn.execute(
            "SELECT * FROM works WHERE subject_id = ?", (subject_id,)
        ).fetchone()
        if not work:
            raise ValueError(f"Work not found: subject_id={subject_id}")

        rows = conn.execute(
            """
            SELECT ca.x, ca.y, ca.specificity, ca.reasoning
            FROM comment_annotations ca
            JOIN comments c ON c.id = ca.comment_id
            WHERE c.subject_id = ? AND ca.run_id = ?
            """,
            (subject_id, run_id),
        ).fetchall()

    if not rows:
        raise ValueError(f"No annotations for subject_id={subject_id}")

    xs = [r["x"] for r in rows]
    ys = [r["y"] for r in rows]
    specs = [r["specificity"] or 0 for r in rows]
    reas = [r["reasoning"] or 0 for r in rows]
    sizes = [20 + (r or 0) * 80 for r in reas]

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(xs, ys, c=specs, s=sizes, cmap="viridis", alpha=0.7, edgecolors="grey", linewidths=0.3)
    plt.colorbar(sc, ax=ax, label="specificity")
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("情绪性 ← → 分析性 (x)")
    ax.set_ylabel("文本外依据 ← → 文本内依据 (y)")

    title_cn = work["title_cn"] or work["title"] or str(subject_id)
    rank = work["rank"] or "?"
    score = work["rating_score"] or "?"
    ax.set_title(f"{title_cn} | Rank {rank} | {score} | {len(rows)} 条评论")

    # Quadrant labels
    ax.text(0.7, 0.85, "内+分析", fontsize=9, ha="center", alpha=0.6)
    ax.text(-0.7, 0.85, "内+情绪", fontsize=9, ha="center", alpha=0.6)
    ax.text(0.7, -0.85, "外+分析", fontsize=9, ha="center", alpha=0.6)
    ax.text(-0.7, -0.85, "外+情绪", fontsize=9, ha="center", alpha=0.6)

    out = output or EXPORTS_DIR / f"scatter_{subject_id}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot scatter for one work")
    parser.add_argument("--subject-id", type=int, required=True)
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    out = plot_scatter(args.subject_id, run_id=args.run_id, output=Path(args.output) if args.output else None)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
