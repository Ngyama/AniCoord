"""阶段 4:在 gemini 留出的测试集上评测 LoRA 模型。

加载基座 + LoRA 适配器,对 test_random / test_works 批量推理,解析 6 维 JSON,
计算 MAE 与象限一致率,输出报告。

用法:
    python -m src.training.evaluate --adapter data/models/qwen3-8b-qlora
    python -m src.training.evaluate --adapter data/models/qwen3-8b-qlora --split test_works
    python -m src.training.evaluate --adapter data/models/qwen3-8b-qlora --limit 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.analysis.aggregate import classify_quadrant
from src.annotation.llm_client import extract_json
from src.annotation.prompt import build_prompt
from src.config import MODELS_DIR, QUADRANT_THRESHOLDS, TRAINING_DIR, fix_ssl_cert_env
from src.training.build_dataset import TARGET_FIELDS
from src.training.train_qlora import _patch_path_read_text_utf8


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_adapter_path(adapter_dir: Path) -> Path:
    """优先根目录,否则用最新 checkpoint-*。"""
    for candidate in [adapter_dir, *sorted(adapter_dir.glob("checkpoint-*"), key=_ckpt_step, reverse=True)]:
        if not candidate.is_dir():
            continue
        if (candidate / "adapter_model.safetensors").exists() or (candidate / "adapter_model.bin").exists():
            return candidate
    return adapter_dir


def _ckpt_step(path: Path) -> int:
    try:
        return int(path.name.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _read_base_model(adapter_dir: Path, model_arg: str | None) -> str:
    if model_arg:
        return model_arg
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = cfg.get("base_model_name_or_path")
        if base:
            return base
    return "Qwen/Qwen3-8B"


def _quadrant_from_xy(x: float, y: float) -> str:
    th = QUADRANT_THRESHOLDS
    return classify_quadrant(
        x,
        y,
        confidence=1.0,
        axis_threshold=float(th.get("axis", 0.2)),
        confidence_threshold=float(th.get("confidence_unclear", 0.5)),
    )


def _apply_chat_prompt(tokenizer, messages: list[dict]) -> str:
    """Qwen3 默认会输出 thinking 链;推理时必须 enable_thinking=False。"""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _strip_thinking(text: str) -> str:
    """去掉 Qwen3 thinking 块,只留最终回答再解析 JSON。"""
    close = "</" + "redacted_thinking>"
    if close in text:
        text = text.split(close, 1)[-1]
    return text.strip()


def _parse_prediction(text: str) -> dict[str, float]:
    data = extract_json(_strip_thinking(text))
    out: dict[str, float] = {}
    for field in TARGET_FIELDS:
        if field not in data:
            raise KeyError(field)
        out[field] = float(data[field])
    return out


def _mae(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        return float("nan")
    return sum(abs(a - b) for a, b in pairs) / len(pairs)


def load_lora_model(adapter_dir: Path, model_name: str | None = None):
    """加载基座(4-bit) + LoRA 适配器,返回 (model, tokenizer, base_model_name)。"""
    adapter_dir = _resolve_adapter_path(adapter_dir)
    base_model = _read_base_model(adapter_dir, model_name)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU。")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # decoder-only 生成必须左 padding,否则批量生成会错位、解析全失败。
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model, tokenizer, base_model


def predict_comment_texts(
    model,
    tokenizer,
    texts: list[str],
    *,
    batch_size: int = 1,
    max_new_tokens: int = 128,
    max_prompt_len: int = 2048,
    log_every: int = 20,
) -> list[dict[str, float] | None]:
    """对评论原文逐条本地推理,返回解析后的 6 维 dict;失败为 None。"""
    import sys
    import time

    import torch

    results: list[dict[str, float] | None] = []
    total = len(texts)
    t0 = time.time()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        prompts = [
            _apply_chat_prompt(tokenizer, [{"role": "user", "content": build_prompt(t)}])
            for t in batch
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for i in range(len(batch)):
            gen = tokenizer.decode(outputs[i, input_len:], skip_special_tokens=True).strip()
            try:
                results.append(_parse_prediction(gen))
            except (ValueError, KeyError, json.JSONDecodeError, TypeError):
                results.append(None)
        done = len(results)
        if log_every > 0 and (done % log_every == 0 or done == total):
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  推理进度 {done}/{total} ({done/total:.0%})  "
                f"{rate:.2f}条/s  已用{elapsed/60:.1f}分  剩余约{eta/60:.1f}分",
                flush=True,
                file=sys.stdout,
            )
    return results


def _evaluate_split(
    model,
    tokenizer,
    rows: list[dict],
    *,
    batch_size: int,
    max_new_tokens: int,
    max_prompt_len: int,
    debug: int = 0,
) -> dict[str, Any]:
    import torch

    parsed = 0
    failed = 0
    shown = 0
    field_pairs: dict[str, list[tuple[float, float]]] = {f: [] for f in TARGET_FIELDS}
    quadrant_pairs: list[tuple[str, str]] = []

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts: list[str] = []
        for ex in batch:
            user_content = ex["messages"][0]["content"]
            msgs = [{"role": "user", "content": user_content}]
            prompts.append(_apply_chat_prompt(tokenizer, msgs))

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for i, ex in enumerate(batch):
            gen_ids = outputs[i, input_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            target = ex["target"]
            try:
                pred = _parse_prediction(text)
                parsed += 1
                for field in TARGET_FIELDS:
                    field_pairs[field].append((pred[field], float(target[field])))
                quadrant_pairs.append(
                    (_quadrant_from_xy(pred["x"], pred["y"]), _quadrant_from_xy(target["x"], target["y"]))
                )
            except (ValueError, KeyError, json.JSONDecodeError, TypeError):
                failed += 1
                if shown < debug:
                    print(f"  [解析失败示例] {text!r}")
                    shown += 1

    mae = {field: round(_mae(field_pairs[field]), 4) for field in TARGET_FIELDS}
    quad_agree = (
        sum(1 for p, t in quadrant_pairs if p == t) / len(quadrant_pairs) if quadrant_pairs else float("nan")
    )
    return {
        "n_total": len(rows),
        "n_parsed": parsed,
        "n_failed": failed,
        "parse_rate": round(parsed / len(rows), 4) if rows else 0.0,
        "mae": mae,
        "mae_mean": round(sum(mae.values()) / len(mae), 4) if mae else float("nan"),
        "quadrant_agreement": round(quad_agree, 4),
        "targets": {
            "x_y_mae": 0.15,
            "quadrant_agreement": 0.80,
        },
    }


def evaluate(
    adapter_dir: Path,
    data_dir: Path,
    *,
    model_name: str | None,
    splits: list[str],
    batch_size: int,
    max_new_tokens: int,
    max_prompt_len: int,
    limit: int | None,
    out_path: Path | None,
    debug: int = 0,
) -> dict[str, Any]:
    adapter_dir = _resolve_adapter_path(adapter_dir)
    print(f"适配器: {adapter_dir}")
    model, tokenizer, base_model = load_lora_model(adapter_dir, model_name)
    print(f"基座: {base_model}")

    report: dict[str, Any] = {
        "adapter": str(adapter_dir),
        "base_model": base_model,
        "splits": {},
    }

    for split in splits:
        path = data_dir / f"{split}.jsonl"
        if not path.exists():
            print(f"跳过 {split}: 找不到 {path}")
            continue
        rows = _load_jsonl(path)
        if limit is not None:
            rows = rows[:limit]
        print(f"\n评测 {split} ({len(rows)} 条)...")
        stats = _evaluate_split(
            model,
            tokenizer,
            rows,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_prompt_len=max_prompt_len,
            debug=debug,
        )
        report["splits"][split] = stats
        _print_split(split, stats)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已保存: {out_path}")

    return report


def _print_split(name: str, stats: dict[str, Any]) -> None:
    print(f"  [{name}] 解析成功 {stats['n_parsed']}/{stats['n_total']} ({stats['parse_rate']:.1%})")
    if stats["n_failed"]:
        print(f"  解析失败: {stats['n_failed']}")
    mae = stats["mae"]
    print(
        f"  MAE  x={mae['x']:.4f}  y={mae['y']:.4f}  "
        f"spec={mae['specificity']:.4f}  reas={mae['reasoning']:.4f}  "
        f"emo={mae['emotional_intensity']:.4f}  id={mae['identity_score']:.4f}"
    )
    print(f"  平均 MAE: {stats['mae_mean']:.4f}  象限一致率: {stats['quadrant_agreement']:.1%}")
    ok_x = mae["x"] <= stats["targets"]["x_y_mae"]
    ok_y = mae["y"] <= stats["targets"]["x_y_mae"]
    ok_q = stats["quadrant_agreement"] >= stats["targets"]["quadrant_agreement"]
    print(
        f"  达标: x MAE {'✓' if ok_x else '✗'}  y MAE {'✓' if ok_y else '✗'}  "
        f"象限 {'✓' if ok_q else '✗'}"
    )


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    fix_ssl_cert_env()
    _patch_path_read_text_utf8()

    p = argparse.ArgumentParser(description="评测 LoRA 模型（gemini 测试集）")
    p.add_argument("--adapter", type=Path, required=True, help="LoRA 适配器目录")
    p.add_argument("--model", default=None, help="基座模型（默认从 adapter_config.json 读取）")
    p.add_argument("--data-dir", type=Path, default=TRAINING_DIR)
    p.add_argument(
        "--split",
        choices=["test_random", "test_works", "both"],
        default="both",
        help="评测哪个切分（默认 both）",
    )
    p.add_argument("--batch-size", type=int, default=1, help="批量大小（默认 1 最稳）")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument(
        "--max-prompt-len",
        type=int,
        default=2048,
        help="编码 prompt 时的最大长度（勿用 512,会截掉评论）",
    )
    p.add_argument("--limit", type=int, default=None, help="每个 split 最多评多少条")
    p.add_argument("--debug", type=int, default=0, help="打印前 N 条解析失败的原始输出")
    p.add_argument(
        "--out",
        type=Path,
        default=MODELS_DIR / "eval_report.json",
        help="评测报告 JSON 路径",
    )
    args = p.parse_args()

    splits = ["test_random", "test_works"] if args.split == "both" else [args.split]
    evaluate(
        adapter_dir=args.adapter,
        data_dir=args.data_dir,
        model_name=args.model,
        splits=splits,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_len=args.max_prompt_len,
        limit=args.limit,
        out_path=args.out,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
