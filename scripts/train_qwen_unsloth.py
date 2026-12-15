"""Fine-tune Qwen 3.5 0.8B on the ML Architecture Gherkin superset using Unsloth.

Example usage:
    python scripts/train_qwen_unsloth.py
    python scripts/train_qwen_unsloth.py --epochs 3 --batch-size 4 --save-merged
    python scripts/train_qwen_unsloth.py --load-in-4bit --lora-r 32
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = REPO_ROOT / "data" / "ml-arch-sft-train.jsonl"
DEFAULT_VAL = REPO_ROOT / "data" / "ml-arch-sft-val.jsonl"
DEFAULT_OUT = REPO_ROOT / "checkpoints" / "qwen3.5-0.8b-ml-arch-lora"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unsloth SFT for Qwen 3.5 0.8B on ML-Arch Gherkin")
    p.add_argument("--model", default="unsloth/Qwen3.5-0.8B", help="Base HF/Unsloth model ID")
    p.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN, help="Train JSONL path")
    p.add_argument("--val-file", type=Path, default=DEFAULT_VAL, help="Validation JSONL path")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for LoRA adapter")
    p.add_argument("--max-seq-len", type=int, default=1024, help="Max sequence length")
    p.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit QLoRA (default: 16-bit LoRA)")
    p.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    p.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=4, help="Per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--save-merged", action="store_true", help="Also save merged 16-bit weights")
    p.add_argument("--report-to", default="none", help="Logging backend (none, tensorboard, wandb)")
    p.add_argument("--skip-sample", action="store_true", help="Skip post-training inference check")
    return p.parse_args()


def format_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def main() -> int:
    args = parse_args()

    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if not args.val_file.exists():
        raise FileNotFoundError(f"Val file not found: {args.val_file}")

    # Import Unsloth before transformers/trl/peft for kernel patching
    import torch
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.val_file)},
    )

    def formatting_prompts_func(examples: dict[str, Any]) -> dict[str, list[str]]:
        texts = [format_chat(tokenizer, msgs, add_generation_prompt=False) for msgs in examples["messages"]]
        return {"text": texts}

    train_ds = dataset["train"].map(formatting_prompts_func, batched=True, remove_columns=dataset["train"].column_names)
    val_ds = dataset["validation"].map(formatting_prompts_func, batched=True, remove_columns=dataset["validation"].column_names)

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and is_bfloat16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_len,
            packing=False,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=has_cuda and (not use_bf16),
            bf16=use_bf16,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=25,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            optim="adamw_8bit" if has_cuda else "adamw_torch",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=args.seed,
            output_dir=str(args.out_dir),
            report_to=args.report_to,
        ),
    )

    # Mask loss so we only train on the assistant's Gherkin output
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train()

    lora_dir = args.out_dir / "final_lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved LoRA adapter to {lora_dir}")

    if args.save_merged:
        merged_dir = args.out_dir / "merged_16bit"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        print(f"Saved merged 16-bit model to {merged_dir}")

    if not args.skip_sample:
        FastLanguageModel.for_inference(model)
        sample_msgs = dataset["validation"][0]["messages"][:2]  # system + user
        prompt_text = format_chat(tokenizer, sample_msgs, add_generation_prompt=True)
        inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
        )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        print("\n--- Validation Sample Generation ---")
        print("User:", sample_msgs[1]["content"])
        print("\nGenerated Gherkin:\n" + tokenizer.decode(gen_tokens, skip_special_tokens=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
