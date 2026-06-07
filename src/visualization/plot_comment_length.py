"""Bar chart: average comment length (characters) per work, all comments.

Counts every comment in the ``comments`` table (not the annotation sample),
grouped by work, using character length of the trimmed text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session
from src.visualization.fonts import setup_chinese_font


def plot_comment_length(
    top: int = 24,
    output: Path | None = None,
    sort_by_length: bool = True,
) -> Path:
    setup_chinese_font("DengXian")
    ensure_data_dirs()

    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT w.rank, w.title_cn, w.title, w.subject_id,
                   COUNT(c.id) AS n,
                   AVG(LENGTH(TRIM(c.text))) AS avg_len,
                   MAX(LENGTH(TRIM(c.text))) AS max_len
            FROM works w
            JOIN comments c ON c.subject_id = w.subject_id
            WHERE c.text IS NOT NULL AND TRIM(c.text) <> ''
            GROUP BY w.id
            ORDER BY w.rank IS NULL, w.rank ASC
            LIMIT ?
            """,
            (top,),
        ).fetchall()

        overall = conn.execute(
            "SELECT AVG(LENGTH(TRIM(text))) FROM comments WHERE text IS NOT NULL AND TRIM(text) <> ''"
        ).fetchone()[0]

    if not rows:
        raise ValueError("No comments found")

    data = list(rows)
    if sort_by_length:
        data.sort(key=lambda r: r["avg_len"], reverse=False)  # ascending -> longest on top (barh)

    labels = []
    for r in data:
        name = r["title_cn"] or r["title"] or str(r["subject_id"])
        labels.append(f"#{r['rank']} {name}")
    avg_lens = [r["avg_len"] for r in data]

    n_bars = len(data)
    fig, ax = plt.subplots(figsize=(11, max(7, n_bars * 0.42)))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y = range(n_bars)
    bars = ax.barh(list(y), avg_lens, color="#4c6ef5", alpha=0.9, height=0.66, zorder=3)

    # Value label at the end of each bar.
    for rect, v, r in zip(bars, avg_lens, data):
        ax.text(
            v + max(avg_lens) * 0.01, rect.get_y() + rect.get_height() / 2,
            f"{v:.0f} 字 · {r['n']}条", va="center", ha="left",
            fontsize=8, color="#495057",
        )

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(avg_lens) * 1.18)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#ced4da")
    ax.tick_params(left=False, bottom=False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e9ecef", linewidth=0.8, zorder=0)

    ax.set_xlabel("平均字数", color="#495057")
    ax.set_title(
        "Top24 动画短评平均字数",
        fontsize=16, fontweight="bold", color="#212529", pad=14,
    )

    out = output or EXPORTS_DIR / "comment_length.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot average comment length per work")
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--by-rank", action="store_true",
        help="Order bars by rank instead of by average length",
    )
    args = parser.parse_args()
    out = plot_comment_length(
        top=args.top,
        output=Path(args.output) if args.output else None,
        sort_by_length=not args.by_rank,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
