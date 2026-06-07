"""阶段 3:对 Qwen3-8B 做 4-bit QLoRA 生成式 SFT 微调。

读取 build_dataset.py 产出的 train.jsonl / val.jsonl（chat 格式),用 4-bit
NF4 量化 + LoRA 适配器在单张 5070 Ti(16GB) 上微调,只对 assistant 回复
(6 维打分 JSON)计算 loss,最后把适配器存到 data/models/<run-name>/。

依赖见 requirements-train.txt。运行前请确认已装好对应 CUDA 的 PyTorch。

用法:
    python -m src.training.train_qlora
    python -m src.training.train_qlora --model Qwen/Qwen3-8B --epochs 3
    python -m src.training.train_qlora --batch-size 2 --grad-accum 8 --lr 2e-4

显存不够时:调小 --batch-size、调大 --grad-accum、调小 --max-len。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import MODELS_DIR, TRAINING_DIR, fix_ssl_cert_env


def _patch_path_read_text_utf8() -> None:
    """Windows 日语/中文区域默认 cp932/cp936,trl 读 UTF-8 jinja 模板会炸,导入前打补丁。"""
    import pathlib

    if getattr(pathlib.Path.read_text, "_armotion_utf8", False):
        return
    _orig = pathlib.Path.read_text

    def read_text(self, *args, **kwargs):  # noqa: ANN001
        if "encoding" not in kwargs and not args:
            kwargs["encoding"] = "utf-8"
        return _orig(self, *args, **kwargs)

    read_text._armotion_utf8 = True  # type: ignore[attr-defined]
    pathlib.Path.read_text = read_text  # type: ignore[method-assign]


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QLoRA 微调 Qwen3-8B（生成式 SFT）")
    p.add_argument("--model", default="Qwen/Qwen3-8B", help="基座模型（HF repo 或本地路径）")
    p.add_argument("--data-dir", type=Path, default=TRAINING_DIR, help="build_dataset 输出目录")
    p.add_argument("--run-name", default="qwen3-8b-qlora", help="输出子目录名")
    p.add_argument("--out-dir", type=Path, default=None, help="输出目录（默认 data/models/<run-name>）")

    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=2, help="每设备 batch（显存紧就设 1）")
    p.add_argument("--grad-accum", type=int, default=8, help="梯度累积步数")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--max-len",
        type=int,
        default=2048,
        help="最大 token 长度（单条样本约 1250 token,低于 1536 会截掉标签导致 loss=0）",
    )

    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    p.add_argument(
        "--no-grad-checkpoint",
        dest="grad_checkpoint",
        action="store_false",
        help="关闭梯度检查点;显存够时能明显加速（batch=1 通常放得下）",
    )
    p.set_defaults(grad_checkpoint=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="只取少量样本快速跑通流程（验证环境，不产出可用模型）",
    )
    return p


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = _build_arg_parser().parse_args()
    fix_ssl_cert_env()
    _patch_path_read_text_utf8()

    # 重依赖放到运行时再导入,避免只跑爬虫/标注的人 import 本模块就报错。
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:  # noqa: BLE001
        raise SystemExit(
            f"缺少训练依赖: {e}\n请先安装:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
            "  pip install -r requirements-train.txt"
        )

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU。QLoRA 需要 NVIDIA GPU,请检查 PyTorch/驱动安装。")

    train_path = args.data_dir / "train.jsonl"
    val_path = args.data_dir / "val.jsonl"
    if not train_path.exists():
        raise SystemExit(f"找不到 {train_path}，请先运行 python -m src.training.build_dataset")

    out_dir = args.out_dir or (MODELS_DIR / args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"基座模型: {args.model}")
    print(f"训练数据: {train_path}")
    print(f"输出目录: {out_dir}")

    # ---- 数据 ----
    data_files = {"train": str(train_path)}
    if val_path.exists():
        data_files["validation"] = str(val_path)
    ds = load_dataset("json", data_files=data_files)
    if args.smoke_test:
        ds["train"] = ds["train"].select(range(min(64, len(ds["train"]))))
        if "validation" in ds:
            ds["validation"] = ds["validation"].select(range(min(16, len(ds["validation"]))))
        print(f"[smoke-test] train={len(ds['train'])}")

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # prompt-completion 格式 + completion_only_loss,比 assistant_only_loss 更稳。
    def _to_prompt_completion(ex: dict) -> dict:
        return {
            "prompt": ex["messages"][0]["content"],
            "completion": ex["messages"][1]["content"],
        }

    ds = ds.map(
        _to_prompt_completion,
        remove_columns=ds["train"].column_names,
    )

    sample_text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": ds["train"][0]["prompt"]},
            {"role": "assistant", "content": ds["train"][0]["completion"]},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    sample_len = len(tokenizer.encode(sample_text))
    print(f"样本 token 长度（约）: {sample_len}  max_length={args.max_len}")
    if sample_len > args.max_len:
        raise SystemExit(
            f"max_length={args.max_len} 小于样本长度 {sample_len},标签会被截断、loss 恒为 0。"
            "请加大 --max-len（建议 2048）或减小 prompt。"
        )

    # ---- 4-bit 量化 ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        max_length=args.max_len,
        packing=False,
        completion_only_loss=True,
        bf16=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        eval_strategy="steps" if "validation" in ds else "no",
        eval_steps=args.eval_steps,
        gradient_checkpointing=args.grad_checkpoint,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.grad_checkpoint else None,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"\n训练完成。LoRA 适配器已保存到: {out_dir}")
    print("下一步评测:  python -m src.training.evaluate --adapter " + str(out_dir))


if __name__ == "__main__":
    main()
