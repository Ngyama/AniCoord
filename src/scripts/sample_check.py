"""Interactive random sample review for LLM comment annotations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.analysis.aggregate import classify_quadrant
from src.config import EXPORTS_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id


def _fetch_samples(conn, run_id: int, n: int) -> list:
    return conn.execute(
        """
        SELECT
            ca.id AS annotation_id,
            c.id AS comment_id,
            c.subject_id,
            w.rank AS work_rank,
            w.title_cn,
            c.text,
            ca.x, ca.y, ca.confidence,
            ca.specificity, ca.reasoning,
            ca.emotional_intensity, ca.identity_score,
            ca.quadrant AS llm_quadrant,
            ca.short_reason
        FROM comment_annotations ca
        JOIN comments c ON c.id = ca.comment_id
        LEFT JOIN works w ON w.subject_id = c.subject_id
        WHERE ca.run_id = ?
        ORDER BY RANDOM()
        LIMIT ?
        """,
        (run_id, n),
    ).fetchall()


def _rule_quadrant(x: float, y: float, confidence: float) -> str:
    return classify_quadrant(x, y, confidence)


def _print_item(idx: int, total: int, row) -> None:
    rule_q = _rule_quadrant(row["x"], row["y"], row["confidence"])
    mismatch = "  [!]" if rule_q != row["llm_quadrant"] else ""
    title = row["title_cn"] or f"subject {row['subject_id']}"
    rank = row["work_rank"] if row["work_rank"] is not None else "?"

    print()
    print("=" * 72)
    print(
        f"=== {idx} / {total}  "
        f"(comment_id={row['comment_id']}, annotation_id={row['annotation_id']}) ==="
    )
    print(f"作品: Rank {rank}  {title}")
    print("-" * 72)
    print("原评论:")
    print(f"  {row['text']}")
    print("-" * 72)
    print(
        f"评分:  x={row['x']:+.2f}  y={row['y']:+.2f}  "
        f"conf={row['confidence']:.2f}  "
        f"spec={row['specificity']:.2f}  reas={row['reasoning']:.2f}"
    )
    print(
        f"       emo={row['emotional_intensity']:.2f}  "
        f"id={row['identity_score']:.2f}"
    )
    print(f"LLM象限:   {row['llm_quadrant']}{mismatch}")
    print(f"规则象限:  {rule_q}  (聚合分析以规则为准)")
    print(f"理由:  {row['short_reason'] or '(空)'}")
    print("-" * 72)
    print("操作: [Enter] 通过  |  [s] 标记可疑  |  [q] 退出")


def _write_report(path: Path, run_id: int, suspicious: list, reviewed: int, total: int) -> None:
    lines = [
        f"sample_check run_id={run_id}",
        f"reviewed {reviewed}/{total}, suspicious {len(suspicious)}",
        "",
    ]
    for item in suspicious:
        row = item["row"]
        lines.append(f"--- comment_id={row['comment_id']} ---")
        lines.append(f"text: {row['text']}")
        lines.append(
            f"x={row['x']} y={row['y']} conf={row['confidence']} "
            f"llm={row['llm_quadrant']} rule={item['rule_quadrant']}"
        )
        lines.append(f"reason: {row['short_reason']}")
        lines.append(f"note: {item.get('note', '')}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_list_only(rows: list, run_id: int) -> int:
    print(f"\n非交互模式: run_id={run_id}, samples={len(rows)}\n")
    for i, row in enumerate(rows, start=1):
        _print_item(i, len(rows), row)
    return 0


def run_interactive(rows: list, run_id: int, report_path: Path) -> int:
    suspicious: list[dict] = []
    total = len(rows)
    reviewed = 0

    print(f"\n开始抽样校验 (run_id={run_id}, n={total})")
    print("你只需要判断「模型标注是否合理」，不需要改数据库里的分数。")
    print("发现系统性问题时，去改 src/annotation/prompt.py 后重新 run_annotation。\n")

    for i, row in enumerate(rows, start=1):
        reviewed = i
        _print_item(i, total, row)
        try:
            choice = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n已中断。")
            break

        if choice == "q":
            print("提前结束。")
            break
        if choice == "s":
            note = input("  可选备注 (直接 Enter 跳过): ").strip()
            suspicious.append({
                "row": row,
                "rule_quadrant": _rule_quadrant(row["x"], row["y"], row["confidence"]),
                "note": note,
            })
            print("  -> 已标记为可疑")
        else:
            print("  -> 通过")

    print()
    print("=" * 72)
    print(f"已浏览 {reviewed}/{total} 条，可疑 {len(suspicious)} 条")
    if suspicious:
        print("\n可疑列表:")
        for item in suspicious:
            r = item["row"]
            snippet = (r["short_reason"] or "")[:50]
            print(f"  - comment_id={r['comment_id']}: {snippet}")
        _write_report(report_path, run_id, suspicious, reviewed, total)
        print(f"\n可疑条目已写入: {report_path}")
    else:
        print("未发现标记项。若整体合理，可扩大 run_annotation 批量。")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Random sample review for LLM annotations (no DB edits)",
    )
    parser.add_argument("-n", "--n", type=int, default=30, help="Sample size")
    parser.add_argument("--run-id", type=int, default=None, help="Annotation run id (default: latest)")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print samples without interactive prompts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Write suspicious items to file (default: data/exports/sample_check_suspicious_run{id}.txt)",
    )
    args = parser.parse_args()

    with db_session() as conn:
        run_id = args.run_id or get_latest_run_id(conn)
        if run_id is None:
            print("No annotation run found. Run: python -m src.scripts.run_annotation --limit 30")
            sys.exit(1)

        count = conn.execute(
            "SELECT COUNT(*) FROM comment_annotations WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
        if count == 0:
            print(f"run_id={run_id} has no annotations.")
            sys.exit(1)

        n = min(args.n, count)
        rows = _fetch_samples(conn, run_id, n)

    ensure_data_dirs()
    report_path = Path(args.output) if args.output else (
        EXPORTS_DIR / f"sample_check_suspicious_run{run_id}.txt"
    )

    if args.list_only or not sys.stdin.isatty():
        sys.exit(run_list_only(rows, run_id))

    sys.exit(run_interactive(rows, run_id, report_path))


if __name__ == "__main__":
    main()
