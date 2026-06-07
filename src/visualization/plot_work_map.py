"""Work-level 2D map: every work plotted at its mean (x, y).

Each of the top-N works becomes a single point positioned at the mean of all
its annotated comments. This is an overview/comparison view; because it averages
per work, it hides within-work spread (a polarized work can land near the origin).
Use it alongside the per-work scatter and the stacked-bar chart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id
from src.visualization.fonts import setup_chinese_font


METRIC_LABELS = {
    "specificity": "具体度",
    "reasoning": "论证度",
    "emotional_intensity": "情绪强度",
    "identity_score": "粉丝/控评倾向",
}
METRIC_COLUMN = {
    "specificity": "mean_specificity",
    "reasoning": "mean_reasoning",
    "emotional_intensity": "mean_emotional_intensity",
    "identity_score": "mean_identity_score",
}


def plot_work_map(
    top: int = 24,
    run_id: int | None = None,
    output: Path | None = None,
    full_scale: bool = False,
    size_by: str | None = "specificity",
    color_by: str | None = "identity_score",
    show_legend: bool = False,
) -> Path:
    setup_chinese_font("DengXian")
    ensure_data_dirs()

    with db_session() as conn:
        run_id = run_id or get_latest_run_id(conn)
        if run_id is None:
            raise ValueError("No annotation run found")

        rows = conn.execute(
            """
            SELECT w.rank, w.title_cn, w.title, w.subject_id, w.rating_score,
                   wa.mean_x, wa.mean_y, wa.total_comments,
                   wa.mean_specificity, wa.mean_reasoning,
                   wa.mean_emotional_intensity, wa.mean_identity_score,
                   wa.score_reliability_index
            FROM work_analysis wa
            JOIN works w ON w.id = wa.work_id
            WHERE wa.run_id = ? AND wa.mean_x IS NOT NULL AND wa.mean_y IS NOT NULL
            ORDER BY w.rank IS NULL, w.rank ASC
            LIMIT ?
            """,
            (run_id, top),
        ).fetchall()

    if not rows:
        raise ValueError("No work_analysis rows found")

    xs = [r["mean_x"] for r in rows]
    ys = [r["mean_y"] for r in rows]

    ACCENT = "#4c6ef5"  # modern indigo/blue

    # Optional extra dimensions: size encodes one metric, color encodes another.
    SIZE_MIN, SIZE_MAX = 90, 460
    if size_by:
        sv = [(r[METRIC_COLUMN[size_by]] or 0) for r in rows]
        lo, hi = min(sv), max(sv)
        rng = (hi - lo) or 1.0
        sizes = [SIZE_MIN + (v - lo) / rng * (SIZE_MAX - SIZE_MIN) for v in sv]
    else:
        sizes = [220] * len(rows)

    if color_by:
        cv = [(r[METRIC_COLUMN[color_by]] or 0) for r in rows]
        point_kwargs = dict(c=cv, cmap="YlOrRd", vmin=min(cv), vmax=max(cv))
    else:
        point_kwargs = dict(color=ACCENT)

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if full_scale:
        lim_x = lim_y = 1.05
    else:
        # Symmetric zoom around origin so quadrant semantics stay intact.
        m = max(max(abs(v) for v in xs), max(abs(v) for v in ys))
        lim_x = lim_y = m * 1.25 + 0.02

    # Coordinate axes through the origin (the only lines we keep).
    ax.axhline(0, color="#adb5bd", linewidth=1.2, zorder=1)
    ax.axvline(0, color="#adb5bd", linewidth=1.2, zorder=1)

    sc = ax.scatter(
        xs, ys, s=sizes,
        alpha=0.88, edgecolors="white", linewidths=1.5, zorder=3,
        **point_kwargs,
    )

    if show_legend and color_by:
        cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label(METRIC_LABELS[color_by], color="#495057")
        cbar.outline.set_visible(False)

    if show_legend and size_by:
        # Size legend: 3 representative points (low / mid / high metric value).
        handles, labels = sc.legend_elements(
            prop="sizes", num=3, color="#868e96", alpha=0.7,
        )
        lo, hi = min(sv), max(sv)
        legend_labels = [f"{lo:.2f}", f"{(lo + hi) / 2:.2f}", f"{hi:.2f}"]
        leg = ax.legend(
            handles, legend_labels[: len(handles)],
            title=f"点大小 = {METRIC_LABELS[size_by]}",
            loc="lower right", frameon=False, labelspacing=1.4,
            borderpad=1.0, fontsize=9, title_fontsize=9,
        )
        ax.add_artist(leg)

    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(-lim_y, lim_y)

    # Full titles (no truncation); adjustText spreads them to avoid overlap.
    texts = []
    for r, x, y in zip(rows, xs, ys):
        name = r["title_cn"] or r["title"] or str(r["subject_id"])
        texts.append(
            ax.text(x, y, f"#{r['rank']} {name}", fontsize=8, color="#343a40", zorder=4)
        )

    from adjustText import adjust_text

    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.15, 1.4),
        arrowprops=dict(arrowstyle="-", color="#c0c4cc", lw=0.6),
        only_move={"text": "xy", "static": "xy", "explode": "xy", "pull": "xy"},
    )

    # Modern look: drop the frame box, grid and ticks entirely.
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    # Axis meaning shown as light end-labels instead of a boxed axis.
    ax.text(lim_x, 0.012 * lim_y, "分析性 →", ha="right", va="bottom", fontsize=10, color="#868e96")
    ax.text(-lim_x, 0.012 * lim_y, "← 情绪性", ha="left", va="bottom", fontsize=10, color="#868e96")
    ax.text(0.012 * lim_x, lim_y, "文本内依据 ↑", ha="left", va="top", fontsize=10, color="#868e96")
    ax.text(0.012 * lim_x, -lim_y, "文本外依据 ↓", ha="left", va="bottom", fontsize=10, color="#868e96")

    ax.set_title(
        "Top24 动画短评倾向",
        fontsize=16, fontweight="bold", color="#212529", pad=16,
    )

    # Quadrant labels at the corners of the current view.
    for tx, ty, label, ha, va in [
        (lim_x * 0.96, lim_y * 0.96, "内 + 分析", "right", "top"),
        (-lim_x * 0.96, lim_y * 0.96, "内 + 情绪", "left", "top"),
        (lim_x * 0.96, -lim_y * 0.96, "外 + 分析", "right", "bottom"),
        (-lim_x * 0.96, -lim_y * 0.96, "外 + 情绪", "left", "bottom"),
    ]:
        ax.text(tx, ty, label, ha=ha, va=va, fontsize=12, color="#ced4da", fontweight="bold")

    out = output or EXPORTS_DIR / f"work_map_run{run_id}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot all works on one mean-x/mean-y map")
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--full-scale",
        action="store_true",
        help="Use full -1..1 axes instead of zooming to the data range",
    )
    metric_choices = ["specificity", "reasoning", "emotional_intensity", "identity_score", "none"]
    parser.add_argument(
        "--size-by", choices=metric_choices, default="specificity",
        help="Metric mapped to point size (default: specificity). 'none' = uniform.",
    )
    parser.add_argument(
        "--color-by", choices=metric_choices, default="identity_score",
        help="Metric mapped to point color (default: identity_score). 'none' = single color.",
    )
    parser.add_argument(
        "--show-legend", action="store_true",
        help="Show the size legend and color bar explaining the encodings",
    )
    args = parser.parse_args()
    out = plot_work_map(
        top=args.top,
        run_id=args.run_id,
        output=Path(args.output) if args.output else None,
        full_scale=args.full_scale,
        size_by=None if args.size_by == "none" else args.size_by,
        color_by=None if args.color_by == "none" else args.color_by,
        show_legend=args.show_legend,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
