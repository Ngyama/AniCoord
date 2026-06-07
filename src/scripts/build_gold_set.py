"""Interactive gold-label builder.

Samples LLM-annotated comments (stratified per work), shows each comment with
its LLM scores, and lets you accept or correct them. Verified labels are stored
in the ``gold_annotations`` table and serve two purposes:

1. A held-out evaluation set (the "ruler" to measure model quality).
2. Optional correction data to mix into training and lift the silver-label ceiling.

Controls per item:
    [Enter] accept LLM scores as-is
    [e]     edit fields one by one (blank keeps current)
    [s]     skip (do not record)
    [q]     save and quit

Resumes automatically: comments already in gold_annotations are skipped.

Usage:
    python -m src.scripts.build_gold_set --n 250
    python -m src.scripts.build_gold_set --n 250 --run-id 16 --per-subject 12
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Optional

from src.analysis.aggregate import classify_quadrant
from src.db import (
    count_gold_annotations,
    db_session,
    get_gold_comment_ids,
    get_latest_run_id,
    list_gold_candidates,
    upsert_gold_annotation,
)
from src.logging_setup import setup_logging

# field -> (display name, low, high)
FIELDS = [
    ("x", "x  情绪(-1) ↔ 分析(+1)", -1.0, 1.0),
    ("y", "y  文本外(-1) ↔ 文本内(+1)", -1.0, 1.0),
    ("specificity", "specificity 具体度", 0.0, 1.0),
    ("reasoning", "reasoning 论证度", 0.0, 1.0),
    ("emotional_intensity", "emotional_intensity 情绪强度", 0.0, 1.0),
    ("identity_score", "identity_score 粉丝/控评", 0.0, 1.0),
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _print_item(idx: int, total: int, row) -> None:
    title = row["title_cn"] or f"subject {row['subject_id']}"
    rank = row["work_rank"] if row["work_rank"] is not None else "?"
    print()
    print("=" * 72)
    print(f"=== {idx} / {total}   comment_id={row['comment_id']} ===")
    print(f"作品: Rank {rank}  {title}")
    print("-" * 72)
    print("原评论:")
    print(f"  {row['text']}")
    print("-" * 72)
    print(
        f"LLM:  x={row['x']:+.2f}  y={row['y']:+.2f}  "
        f"spec={row['specificity']:.2f}  reas={row['reasoning']:.2f}  "
        f"emo={row['emotional_intensity']:.2f}  id={row['identity_score']:.2f}"
    )
    print(f"      象限={row['quadrant']}   conf={row['confidence']:.2f}")
    print(f"      理由: {row['short_reason'] or '(空)'}")
    print("-" * 72)
    print("操作: [Enter]接受  [e]修正  [s]跳过  [q]保存并退出")


def _edit_values(row) -> dict:
    """Prompt field-by-field; blank keeps the current (LLM) value."""
    values = {}
    print("  逐字段修正 (直接 Enter = 保留当前值):")
    for key, label, lo, hi in FIELDS:
        cur = row[key]
        while True:
            raw = input(f"    {label} [当前 {cur:+.2f}]: ").strip()
            if raw == "":
                values[key] = cur
                break
            try:
                v = float(raw)
            except ValueError:
                print("      ! 请输入数字，或直接 Enter 保留")
                continue
            values[key] = _clamp(v, lo, hi)
            if not math.isclose(values[key], v):
                print(f"      (已截断到合法区间 [{lo}, {hi}] -> {values[key]:+.2f})")
            break
    return values


def _record(conn, row, values: dict, verdict: str, note: str = "", run_id: Optional[int] = None) -> None:
    # Human-verified label is treated as certain -> quadrant decided by x/y.
    quadrant = classify_quadrant(values["x"], values["y"], confidence=1.0)
    upsert_gold_annotation(
        conn,
        {
            "comment_id": row["comment_id"],
            "source_run_id": run_id,
            "x": values["x"],
            "y": values["y"],
            "specificity": values["specificity"],
            "reasoning": values["reasoning"],
            "emotional_intensity": values["emotional_intensity"],
            "identity_score": values["identity_score"],
            "quadrant": quadrant,
            "verdict": verdict,
            "note": note,
        },
    )


def main() -> None:
    setup_logging()
    # Console may default to a non-UTF-8 codec (e.g. cp932); avoid crashes on CJK.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Build a human gold-label set")
    parser.add_argument("-n", "--n", type=int, default=250, help="Target number to review this session")
    parser.add_argument("--run-id", type=int, default=None, help="Source LLM run (default: latest)")
    parser.add_argument(
        "--per-subject", type=int, default=None,
        help="Max candidates sampled per work (default: derived from n / 24)",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    with db_session() as conn:
        run_id = args.run_id or get_latest_run_id(conn)
        if run_id is None:
            print("没有标注 run，先运行 run_annotation。")
            sys.exit(1)

        already = count_gold_annotations(conn)
        exclude = get_gold_comment_ids(conn)

        n_works = conn.execute("SELECT COUNT(*) FROM works").fetchone()[0] or 24
        per_subject = args.per_subject or max(2, math.ceil(args.n / n_works) + 2)

        candidates = list_gold_candidates(
            conn, run_id, per_subject=per_subject, limit=args.n,
            seed=args.seed, exclude_ids=exclude,
        )

        if not candidates:
            print("没有可标注的候选（可能都已标过）。当前金标数:", already)
            sys.exit(0)

        if not sys.stdin.isatty():
            print("非交互环境，无法逐条标注。请在终端运行此脚本。")
            print(f"（候选 {len(candidates)} 条，run_id={run_id}，已存金标 {already} 条）")
            sys.exit(1)

        total = len(candidates)
        print(f"\n金标标注 (run_id={run_id})")
        print(f"已存金标: {already} 条；本次候选: {total} 条")
        print("判断标准用你自己的口径，这就是评测的『尺子』。\n")

        accepted = edited = skipped = 0
        for i, row in enumerate(candidates, start=1):
            _print_item(i, total, row)
            try:
                choice = input("> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n中断，已保存之前的标注。")
                break

            if choice == "q":
                print("保存并退出。")
                break
            if choice == "s":
                skipped += 1
                print("  -> 跳过")
                continue
            if choice == "e":
                values = _edit_values(row)
                note = input("  备注 (可选，Enter 跳过): ").strip()
                _record(conn, row, values, verdict="edit", note=note, run_id=run_id)
                conn.commit()
                edited += 1
                print("  -> 已记录(修正)")
            else:
                values = {k: row[k] for k, _, _, _ in FIELDS}
                _record(conn, row, values, verdict="accept", run_id=run_id)
                conn.commit()
                accepted += 1
                print("  -> 已记录(接受)")

        print()
        print("=" * 72)
        print(f"本次: 接受 {accepted}  修正 {edited}  跳过 {skipped}")
        print(f"金标总数: {count_gold_annotations(conn)} 条")


if __name__ == "__main__":
    main()
