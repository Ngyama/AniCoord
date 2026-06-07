"""Stacked bar chart: quadrant ratios for top N works."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id
from src.visualization.fonts import setup_chinese_font

QUADRANT_LABELS = {
    "internal_analytical": "内+分析",
    "internal_emotional": "内+情绪",
    "external_analytical": "外+分析",
    "external_emotional": "外+情绪",
    "mixed_unclear": "混合/不明",
}

COLORS = {
    "internal_analytical": "#2ecc71",
    "internal_emotional": "#3498db",
    "external_analytical": "#9b59b6",
    "external_emotional": "#e74c3c",
    "mixed_unclear": "#95a5a6",
}


def plot_stacked_bar(top: int = 24, run_id: int | None = None, output: Path | None = None) -> Path:
    setup_chinese_font("DengXian")
    ensure_data_dirs()

    with db_session() as conn:
        run_id = run_id or get_latest_run_id(conn)
        if run_id is None:
            raise ValueError("No annotation run found")

        rows = conn.execute(
            """
            SELECT w.rank, w.title_cn, w.title, w.subject_id,
                   wa.internal_analytical_ratio,
                   wa.internal_emotional_ratio,
                   wa.external_analytical_ratio,
                   wa.external_emotional_ratio,
                   wa.mixed_ratio,
                   wa.unclear_ratio
            FROM work_analysis wa
            JOIN works w ON w.id = wa.work_id
            WHERE wa.run_id = ?
            ORDER BY w.rank IS NULL, w.rank ASC
            LIMIT ?
            """,
            (run_id, top),
        ).fetchall()

    if not rows:
        raise ValueError("No work_analysis rows found")

    labels = []
    data = {k: [] for k in COLORS}
    for r in rows:
        name = (r["title_cn"] or r["title"] or str(r["subject_id"]))[:12]
        labels.append(f"#{r['rank'] or '?'}\n{name}")
        data["internal_analytical"].append(r["internal_analytical_ratio"] or 0)
        data["internal_emotional"].append(r["internal_emotional_ratio"] or 0)
        data["external_analytical"].append(r["external_analytical_ratio"] or 0)
        data["external_emotional"].append(r["external_emotional_ratio"] or 0)
        mixed = (r["mixed_ratio"] or 0) + (r["unclear_ratio"] or 0)
        data["mixed_unclear"].append(mixed)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.5), 8))
    bottom = np.zeros(len(labels))

    for key in COLORS:
        vals = np.array(data[key])
        ax.bar(x, vals, bottom=bottom, label=QUADRANT_LABELS[key], color=COLORS[key], width=0.7)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("比例")
    ax.set_ylim(0, 1)
    ax.set_title(
        "Top24 动画短评倾向比例",
        fontsize=16, fontweight="bold", color="#212529", pad=14,
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    out = output or EXPORTS_DIR / f"stacked_top{len(labels)}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot stacked bar for top works")
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    out = plot_stacked_bar(
        top=args.top,
        run_id=args.run_id,
        output=Path(args.output) if args.output else None,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
