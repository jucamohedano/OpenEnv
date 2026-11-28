# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "datasets",
#   "flash-linear-attention[cuda]==0.6.0",
#   "trackio==0.45.1",
#   "transformers==5.24.1",
#   "trl[peft]==1.18.0",
#   "torchvision",
# ]
# ///
"""Check completion masks and run root-only LoRA SFT on verified REPL turns."""

import argparse
import json
import math
from pathlib import Path


def tokenize_turn(row, tokenizer, template, max_length):
    settings = {
        "tools": row["tools"],
        "chat_template": template,
        "enable_thinking": False,
        "tokenize": True,
        "return_dict": True,
    }
    prompt = tokenizer.apply_chat_template(
        row["prompt"], add_generation_prompt=True, **settings
    )["input_ids"]
    full = tokenizer.apply_chat_template(
        row["prompt"] + row["completion"], add_generation_prompt=False, **settings
    )["input_ids"]
    if not prompt or full[: len(prompt)] != prompt or len(full) == len(prompt):
        raise ValueError("The student template did not preserve the prompt prefix.")
    if len(full) > max_length:
        raise ValueError(
            f"Turn renders to {len(full)} tokens and exceeds {max_length}."
        )
    return {"input_ids": full, "labels": [-100] * len(prompt) + full[len(prompt) :]}


def tokenize_file(path, tokenizer, template, max_length):
    rows = [
        tokenize_turn(json.loads(line), tokenizer, template, max_length)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No verified root turns in {path}.")
    sizes = [len(row["input_ids"]) for row in rows]
    targets = sum(label != -100 for row in rows for label in row["labels"])
    print(
        f"{path}: {len(rows)} turns, {min(sizes)}–{max(sizes)} tokens, {targets} target tokens."
    )
    return rows


def main():
    from transformers import AutoTokenizer
    from trl.chat_template_utils import (
        get_training_chat_template,
        is_chat_template_prefix_preserving,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-revision")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        help="Stop after this epoch's validation and checkpoint, keeping the full learning-rate schedule.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="root-sft")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and (args.validation is None or args.output_dir is None):
        parser.error("training requires --validation and --output-dir")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if (
        args.stop_after_epoch is not None
        and not 1 <= args.stop_after_epoch <= args.epochs
    ):
        parser.error("--stop-after-epoch must be between 1 and --epochs")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    template = (
        tokenizer.chat_template
        if is_chat_template_prefix_preserving(tokenizer)
        else get_training_chat_template(tokenizer)
    )
    if not template:
        raise ValueError("A prefix-preserving student tool-call template is required.")
    train = tokenize_file(args.train, tokenizer, template, args.max_length)
    validation = (
        tokenize_file(args.validation, tokenizer, template, args.max_length)
        if args.validation is not None
        else None
    )
    if args.check_only:
        return

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class SFTCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 100 == 0:
                control.should_save = True

        def on_epoch_end(self, training_args, state, control, **kwargs):
            if (
                args.stop_after_epoch is not None
                and state.epoch >= args.stop_after_epoch
            ):
                control.should_training_stop = True

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.model_revision, dtype="bfloat16"
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(validation),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
        callbacks=[SFTCallback()],
        args=SFTConfig(
            output_dir=str(args.output_dir),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            seed=args.seed,
            max_length=args.max_length,
            dataset_kwargs={"skip_prepare_dataset": True},
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            bf16=True,
            learning_rate=1e-4,
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="trackio",
            project="openenv-rlm-length-generalization",
            run_name=args.run_name,
            push_to_hub=False,
        ),
    )
    training = trainer.train(
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
        )
    )
    if not math.isfinite(training.training_loss):
        raise RuntimeError("The root SFT loss was not finite.")
    if not any(
        parameter.detach().count_nonzero().item()
        for name, parameter in trainer.model.named_parameters()
        if "lora_B" in name and parameter.requires_grad
    ):
        raise RuntimeError("No LoRA B parameter changed from its zero initialization.")
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()
