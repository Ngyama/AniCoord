"""阶段 1-2:清洗银标 + 划分数据集 + 导出 SFT jsonl。

从 comment_annotations（gemini 银标）读取某个 run 的标注，做清洗，按
"整部作品留出 + 其余评论随机切分" 划分为四份，导出生成式 SFT 训练用的
chat-format jsonl，并写一份 manifest.json 记录配置与统计。

输出（默认 data/training/）:
    train.jsonl         训练集（gemini 标注）
    val.jsonl           验证集（调超参 / 早停）
    test_random.jsonl   同分布测试集
    test_works.jsonl    整部作品留出（泛化测试）
    manifest.json       配置 + 统计

每行样本（chat 格式）:
    {
      "comment_id": int, "subject_id": int,
      "messages": [
        {"role": "user", "content": <完整标注 prompt + 评论>},
        {"role": "assistant", "content": <6 维打分的 JSON 字符串>}
      ],
      "target": {x, y, specificity, reasoning, emotional_intensity, identity_score},
      "text": <评论原文>
    }

用法:
    python -m src.training.build_dataset                 # 用最新 run
    python -m src.training.build_dataset --run-id 16
    python -m src.training.build_dataset --holdout-subjects 2907,1270,326
    python -m src.training.build_dataset --include-reason
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from src.annotation.prompt import PROMPT_VERSION, build_prompt
from src.config import DATA_DIR, ensure_data_dirs
from src.db import db_session, get_latest_run_id, utc_now_iso

TARGET_FIELDS = [
    "x",
    "y",
    "specificity",
    "reasoning",
    "emotional_intensity",
    "identity_score",
]


def _fetch_rows(conn, run_id: int) -> list[dict[str, Any]]:
    cur = conn.execute(
        """
        SELECT
            c.id          AS comment_id,
            c.subject_id  AS subject_id,
            c.text        AS text,
            w.rank        AS rank,
            COALESCE(w.title_cn, w.title) AS title,
            ca.x, ca.y, ca.specificity, ca.reasoning,
            ca.emotional_intensity, ca.identity_score,
            ca.confidence, ca.short_reason
        FROM comment_annotations ca
        JOIN comments c ON c.id = ca.comment_id
        LEFT JOIN works w ON w.subject_id = c.subject_id
        WHERE ca.run_id = ?
        """,
        (run_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def _clean(rows: list[dict], min_chars: int, min_conf: float) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    dropped = {"empty": 0, "null_target": 0, "too_short": 0, "low_conf": 0}
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            dropped["empty"] += 1
            continue
        if any(r.get(f) is None for f in TARGET_FIELDS):
            dropped["null_target"] += 1
            continue
        if len(text) < min_chars:
            dropped["too_short"] += 1
            continue
        conf = r.get("confidence")
        if conf is not None and conf < min_conf:
            dropped["low_conf"] += 1
            continue
        r["text"] = text
        kept.append(r)
    return kept, dropped


def _quadrant(x: float, y: float) -> str:
    if x >= 0 and y >= 0:
        return "internal_analytical"
    if x < 0 and y >= 0:
        return "internal_emotional"
    if x >= 0 and y < 0:
        return "external_analytical"
    return "external_emotional"


def _make_example(r: dict, include_reason: bool) -> dict:
    target = {f: round(float(r[f]), 3) for f in TARGET_FIELDS}
    completion_obj = dict(target)
    if include_reason and r.get("short_reason"):
        completion_obj["short_reason"] = r["short_reason"]
    completion = json.dumps(completion_obj, ensure_ascii=False)
    return {
        "comment_id": r["comment_id"],
        "subject_id": r["subject_id"],
        "messages": [
            {"role": "user", "content": build_prompt(r["text"])},
            {"role": "assistant", "content": completion},
        ],
        "target": target,
        "text": r["text"],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _split_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    n = len(rows)
    means = {}
    for f in TARGET_FIELDS:
        means[f] = round(sum(r["target"][f] for r in rows) / n, 3)
    quad: dict[str, int] = {}
    for r in rows:
        q = _quadrant(r["target"]["x"], r["target"]["y"])
        quad[q] = quad.get(q, 0) + 1
    return {"n": n, "mean": means, "quadrant": quad}


def build(
    run_id: int | None,
    out_dir: Path,
    min_chars: int,
    min_conf: float,
    holdout_works: int,
    holdout_subjects: list[int] | None,
    val_frac: float,
    test_frac: float,
    include_reason: bool,
    seed: int,
) -> dict:
    rng = random.Random(seed)
    with db_session() as conn:
        if run_id is None:
            run_id = get_latest_run_id(conn)
            if run_id is None:
                raise SystemExit("找不到任何标注 run，请先跑 run_annotation。")
        rows = _fetch_rows(conn, run_id)

    if not rows:
        raise SystemExit(f"run_id={run_id} 没有标注数据。")

    kept, dropped = _clean(rows, min_chars, min_conf)
    if not kept:
        raise SystemExit("清洗后没有可用样本，请放宽 --min-chars / --min-confidence。")

    # subject -> title 映射（用于 manifest）
    titles: dict[int, str] = {}
    for r in kept:
        titles.setdefault(r["subject_id"], r.get("title") or str(r["subject_id"]))

    subjects = sorted({r["subject_id"] for r in kept})

    if holdout_subjects:
        missing = [s for s in holdout_subjects if s not in subjects]
        if missing:
            raise SystemExit(f"指定的留出作品在数据中不存在: {missing}")
        holdout = list(holdout_subjects)
    else:
        shuffled = subjects[:]
        rng.shuffle(shuffled)
        holdout = sorted(shuffled[: max(0, holdout_works)])

    holdout_set = set(holdout)
    test_works_rows = [r for r in kept if r["subject_id"] in holdout_set]
    rest = [r for r in kept if r["subject_id"] not in holdout_set]
    rng.shuffle(rest)

    n_rest = len(rest)
    n_val = int(n_rest * val_frac)
    n_test = int(n_rest * test_frac)
    val_rows = rest[:n_val]
    test_random_rows = rest[n_val : n_val + n_test]
    train_rows = rest[n_val + n_test :]

    splits = {
        "train": [_make_example(r, include_reason) for r in train_rows],
        "val": [_make_example(r, include_reason) for r in val_rows],
        "test_random": [_make_example(r, include_reason) for r in test_random_rows],
        "test_works": [_make_example(r, include_reason) for r in test_works_rows],
    }

    ensure_data_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ex in splits.items():
        _write_jsonl(out_dir / f"{name}.jsonl", ex)

    manifest = {
        "created_at": utc_now_iso(),
        "run_id": run_id,
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "config": {
            "min_chars": min_chars,
            "min_confidence": min_conf,
            "holdout_works": holdout_works,
            "holdout_subjects": holdout,
            "val_frac": val_frac,
            "test_frac": test_frac,
            "include_reason": include_reason,
        },
        "target_fields": TARGET_FIELDS,
        "raw_rows": len(rows),
        "kept_rows": len(kept),
        "dropped": dropped,
        "holdout_titles": {str(s): titles.get(s, str(s)) for s in holdout},
        "splits": {name: _split_stats(ex) for name, ex in splits.items()},
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def _print_summary(manifest: dict, out_dir: Path) -> None:
    print(f"run_id={manifest['run_id']}  prompt={manifest['prompt_version']}  seed={manifest['seed']}")
    print(f"原始 {manifest['raw_rows']} 条 -> 清洗后 {manifest['kept_rows']} 条")
    d = manifest["dropped"]
    print(
        f"  剔除: 空 {d['empty']} / 缺标 {d['null_target']} / "
        f"过短 {d['too_short']} / 低置信 {d['low_conf']}"
    )
    print("  留出作品(test_works):")
    for sid, title in manifest["holdout_titles"].items():
        print(f"    - {sid}  {title}")
    print("  切分:")
    for name in ("train", "val", "test_random", "test_works"):
        s = manifest["splits"][name]
        if s["n"] == 0:
            print(f"    {name:<12} 0")
            continue
        mx = s["mean"]["x"]
        my = s["mean"]["y"]
        print(f"    {name:<12} {s['n']:>6}   mean_x={mx:+.3f} mean_y={my:+.3f}")
    print(f"输出目录: {out_dir}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="清洗银标并导出 SFT 训练数据集")
    p.add_argument("--run-id", type=int, default=None, help="标注 run id（默认最新）")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_DIR / "training",
        help="输出目录（默认 data/training）",
    )
    p.add_argument(
        "--min-chars",
        type=int,
        default=5,
        help="评论最少字数，低于此值剔除（默认 5，即剔除 ≤4 字）",
    )
    p.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="最低 confidence，低于此值剔除（默认 0.0 全留）",
    )
    p.add_argument(
        "--holdout-works",
        type=int,
        default=3,
        help="随机留出几部整部作品做泛化测试（默认 3）",
    )
    p.add_argument(
        "--holdout-subjects",
        type=str,
        default=None,
        help="逗号分隔的 subject_id，手动指定留出作品（覆盖 --holdout-works）",
    )
    p.add_argument("--val-frac", type=float, default=0.10, help="验证集占比（默认 0.10）")
    p.add_argument("--test-frac", type=float, default=0.05, help="随机测试集占比（默认 0.05）")
    p.add_argument(
        "--include-reason",
        action="store_true",
        help="训练目标里包含 short_reason（默认不含，只学 6 维数值）",
    )
    p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    args = p.parse_args()

    holdout_subjects = None
    if args.holdout_subjects:
        holdout_subjects = [
            int(x.strip()) for x in args.holdout_subjects.split(",") if x.strip()
        ]

    manifest = build(
        run_id=args.run_id,
        out_dir=args.out_dir,
        min_chars=args.min_chars,
        min_conf=args.min_confidence,
        holdout_works=args.holdout_works,
        holdout_subjects=holdout_subjects,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        include_reason=args.include_reason,
        seed=args.seed,
    )
    _print_summary(manifest, args.out_dir)


if __name__ == "__main__":
    main()
