"""对比本地 LoRA 模型 vs Gemini:在同一部作品的评论上各标一遍,看差距。

本地结果写入 comment_annotations(新建 run_id),与 Gemini 的 run 并列存于同一张表。
默认从库里读 Gemini 已有标注(如 run_id=16),不再重复调 API;加 --call-gemini 才实时请求。

用法:
    python -m src.training.compare_gemini --subject 265 --adapter data/models/qwen3-8b-qlora-v2/checkpoint-200 --limit 100
    python -m src.training.compare_gemini --subject 265 --adapter ... --limit 50 --no-gemini
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from src.analysis.aggregate import classify_quadrant
from src.annotation.prompt import PROMPT_VERSION
from src.config import (
    EXPORTS_DIR,
    QUADRANT_THRESHOLDS,
    fix_ssl_cert_env,
)
from src.db import (
    create_annotation_run,
    db_session,
    finish_annotation_run,
    insert_comment_annotation,
)
from src.training.build_dataset import TARGET_FIELDS
from src.training.evaluate import (
    load_lora_model,
    predict_comment_texts,
)
from src.training.train_qlora import _patch_path_read_text_utf8


def _quadrant_from_xy(x: float, y: float) -> str:
    th = QUADRANT_THRESHOLDS
    return classify_quadrant(
        x,
        y,
        confidence=1.0,
        axis_threshold=float(th.get("axis", 0.2)),
        confidence_threshold=float(th.get("confidence_unclear", 0.5)),
    )


def _fetch_comments(
    subject_id: int,
    limit: int,
    seed: int,
    restrict_run_id: int | None = None,
) -> tuple[str, list[dict]]:
    with db_session() as conn:
        work = conn.execute(
            "SELECT COALESCE(title_cn, title) AS title FROM works WHERE subject_id = ?",
            (subject_id,),
        ).fetchone()
        title = work["title"] if work else str(subject_id)
        if restrict_run_id is not None:
            # 只取在指定 run(如 Gemini run_id=16)里已标注过的评论。
            rows = conn.execute(
                """
                SELECT c.id AS id, c.text AS text
                FROM comments c
                JOIN comment_annotations ca
                  ON ca.comment_id = c.id AND ca.run_id = ?
                WHERE c.subject_id = ? AND LENGTH(TRIM(c.text)) >= 5
                ORDER BY c.id
                """,
                (restrict_run_id, subject_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, text FROM comments WHERE subject_id = ? AND LENGTH(TRIM(text)) >= 5 ORDER BY id",
                (subject_id,),
            ).fetchall()
    items = [{"comment_id": r["id"], "text": r["text"].strip()} for r in rows]
    if limit and len(items) > limit:
        import random

        items = random.Random(seed).sample(items, limit)
        items.sort(key=lambda d: d["comment_id"])
    return title, items


def _to_annotation_row(scores: dict[str, float]) -> dict[str, Any]:
    x, y = scores["x"], scores["y"]
    return {
        **scores,
        "confidence": None,
        "quadrant": _quadrant_from_xy(x, y),
        "short_reason": None,
        "raw_json": json.dumps(scores, ensure_ascii=False),
    }


def _save_local_run(
    adapter: Path,
    items: list[dict],
    local: list[dict[str, float] | None],
) -> int:
    """把本地推理结果写入 comment_annotations,返回新 run_id。"""
    model_label = str(adapter).replace("\\", "/")
    saved = 0
    with db_session() as conn:
        run_id = create_annotation_run(
            conn,
            model_name=model_label,
            prompt_version=PROMPT_VERSION,
            notes="local LoRA inference via compare_gemini",
        )
        for item, pred in zip(items, local):
            if pred is None:
                continue
            row = _to_annotation_row(pred)
            insert_comment_annotation(
                conn,
                {
                    "comment_id": item["comment_id"],
                    "run_id": run_id,
                    **row,
                },
            )
            saved += 1
        finish_annotation_run(conn, run_id)
    print(f"本地标注已入库: run_id={run_id}  写入 {saved} 条")
    return run_id


def _load_gemini_from_db(comment_ids: list[int], gemini_run_id: int) -> dict[int, dict[str, float]]:
    if not comment_ids:
        return {}
    placeholders = ",".join("?" * len(comment_ids))
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT comment_id, x, y, specificity, reasoning,
                   emotional_intensity, identity_score
            FROM comment_annotations
            WHERE run_id = ? AND comment_id IN ({placeholders})
            """,
            [gemini_run_id, *comment_ids],
        ).fetchall()
    out: dict[int, dict[str, float]] = {}
    for r in rows:
        out[r["comment_id"]] = {f: float(r[f]) for f in TARGET_FIELDS}
    return out


def _gemini_annotate(texts: list[str]) -> list[dict[str, float] | None]:
    from src.annotation.llm_client import LLMClient

    client = LLMClient()
    out: list[dict[str, float] | None] = []
    for i, text in enumerate(texts, 1):
        try:
            parsed, _ = client.annotate(text)
            out.append({f: float(parsed[f]) for f in TARGET_FIELDS})
        except Exception as e:  # noqa: BLE001
            print(f"  Gemini 第 {i} 条失败: {str(e)[:120]}")
            out.append(None)
        if i % 20 == 0:
            print(f"  Gemini 进度 {i}/{len(texts)}")
    return out


def _mae(pairs: list[tuple[float, float]]) -> float:
    return sum(abs(a - b) for a, b in pairs) / len(pairs) if pairs else float("nan")


def _summarize(
    local: list[dict | None],
    gemini: list[dict | None],
) -> dict[str, Any]:
    field_pairs: dict[str, list[tuple[float, float]]] = {f: [] for f in TARGET_FIELDS}
    quad_pairs: list[tuple[str, str]] = []
    n_both = 0
    for lp, gp in zip(local, gemini):
        if lp is None or gp is None:
            continue
        n_both += 1
        for f in TARGET_FIELDS:
            field_pairs[f].append((lp[f], gp[f]))
        quad_pairs.append(
            (_quadrant_from_xy(lp["x"], lp["y"]), _quadrant_from_xy(gp["x"], gp["y"]))
        )
    mae = {f: round(_mae(field_pairs[f]), 4) for f in TARGET_FIELDS}
    quad_agree = (
        sum(1 for a, b in quad_pairs if a == b) / len(quad_pairs) if quad_pairs else float("nan")
    )
    return {
        "n_compared": n_both,
        "mae": mae,
        "mae_mean": round(sum(mae.values()) / len(mae), 4) if mae else float("nan"),
        "quadrant_agreement": round(quad_agree, 4),
    }


def _write_csv(path: Path, items: list[dict], local: list[dict | None], gemini: list[dict | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["comment_id", "text"]
    for f in TARGET_FIELDS:
        cols += [f"local_{f}", f"gemini_{f}", f"diff_{f}"]
    cols += ["local_quadrant", "gemini_quadrant", "quadrant_match"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for item, lp, gp in zip(items, local, gemini):
            row = [item["comment_id"], item["text"]]
            for f in TARGET_FIELDS:
                lv = lp[f] if lp else ""
                gv = gp[f] if gp else ""
                dv = round(lp[f] - gp[f], 3) if (lp and gp) else ""
                row += [lv, gv, dv]
            lq = _quadrant_from_xy(lp["x"], lp["y"]) if lp else ""
            gq = _quadrant_from_xy(gp["x"], gp["y"]) if gp else ""
            row += [lq, gq, (lq == gq) if (lp and gp) else ""]
            w.writerow(row)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    fix_ssl_cert_env()
    _patch_path_read_text_utf8()

    p = argparse.ArgumentParser(description="本地模型 vs Gemini API 标注对比")
    p.add_argument("--subject", type=int, required=True, help="作品 subject_id")
    p.add_argument("--adapter", type=Path, required=True, help="LoRA 适配器目录")
    p.add_argument("--model", default=None, help="基座模型(默认从 adapter_config 读)")
    p.add_argument("--limit", type=int, default=100, help="对比评论条数(控制 Gemini 花费)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=1, help="本地推理批大小")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-prompt-len", type=int, default=2048)
    p.add_argument("--no-gemini", action="store_true", help="只跑本地,不做对比")
    p.add_argument(
        "--gemini-run-id",
        type=int,
        default=16,
        help="从库里读取 Gemini 标注的 run_id(默认 16)",
    )
    p.add_argument(
        "--call-gemini",
        action="store_true",
        help="实时调 Gemini API(耗额度);默认只读库里已有标注",
    )
    p.add_argument("--out", type=Path, default=None, help="CSV 输出路径")
    args = p.parse_args()

    # 默认(读库对比)时,只跑 Gemini 已标注过的那批评论,避免在未标注评论上浪费推理。
    restrict = None if (args.no_gemini or args.call_gemini) else args.gemini_run_id
    title, items = _fetch_comments(args.subject, args.limit, args.seed, restrict_run_id=restrict)
    if not items:
        raise SystemExit(f"subject={args.subject} 没有可用评论。")
    texts = [it["text"] for it in items]
    print(f"作品: {title} (subject={args.subject})  对比 {len(items)} 条评论\n")

    print("加载本地模型...")
    model, tokenizer, base_model = load_lora_model(args.adapter, args.model)
    print("本地模型推理中...")
    local = predict_comment_texts(
        model,
        tokenizer,
        texts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_len=args.max_prompt_len,
    )
    local_ok = sum(1 for x in local if x is not None)
    print(f"本地解析成功 {local_ok}/{len(local)}")

    local_run_id = _save_local_run(args.adapter, items, local)

    gemini: list[dict | None]
    if args.no_gemini:
        gemini = [None] * len(items)
    elif args.call_gemini:
        print("\nGemini API 标注中(消耗额度)...")
        gemini = _gemini_annotate(texts)
        gem_ok = sum(1 for x in gemini if x is not None)
        print(f"Gemini 解析成功 {gem_ok}/{len(gemini)}")
    else:
        print(f"\n从数据库读取 Gemini 标注 (run_id={args.gemini_run_id})...")
        gemini_map = _load_gemini_from_db([it["comment_id"] for it in items], args.gemini_run_id)
        gemini = [gemini_map.get(it["comment_id"]) for it in items]
        gem_ok = sum(1 for x in gemini if x is not None)
        print(f"库中命中 {gem_ok}/{len(items)} 条(未命中的不参与对比)")

    out_path = args.out or (EXPORTS_DIR / f"compare_subject{args.subject}.csv")
    _write_csv(out_path, items, local, gemini)
    print(f"\n逐条对比已写出: {out_path}")

    if not args.no_gemini:
        summary = _summarize(local, gemini)
        print(f"\n=== 本地 run_id={local_run_id} vs Gemini run_id={args.gemini_run_id} ===")
        print(f"共比对 {summary['n_compared']} 条")
        mae = summary["mae"]
        print(
            f"  MAE  x={mae['x']:.4f}  y={mae['y']:.4f}  "
            f"spec={mae['specificity']:.4f}  reas={mae['reasoning']:.4f}  "
            f"emo={mae['emotional_intensity']:.4f}  id={mae['identity_score']:.4f}"
        )
        print(f"  平均 MAE: {summary['mae_mean']:.4f}")
        print(f"  象限一致率: {summary['quadrant_agreement']:.1%}")


if __name__ == "__main__":
    main()
