import argparse
import json
import logging
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_processed_datasets(data_dir: str, debug_n: Optional[int] = None) -> DatasetDict:
    files = {}
    for split in ["train", "valid", "test"]:
        path = os.path.join(data_dir, f"{split}.jsonl")
        if os.path.exists(path):
            files[split] = path
    if "train" not in files:
        raise FileNotFoundError("Train split not found in processed data directory.")

    LOGGER.info("Loading processed datasets from %s", data_dir)
    raw = load_dataset("json", data_files=files)
    if debug_n is not None:
        for split in list(raw.keys()):
            raw[split] = raw[split].select(range(min(debug_n, len(raw[split]))))
    return raw


def tokenize_datasets(
    datasets: DatasetDict,
    tokenizer: AutoTokenizer,
    max_source_length: int,
    max_target_length: int,
    num_proc: int = 4,
) -> DatasetDict:
    def preprocess(batch: Dict[str, Any]) -> Dict[str, Any]:
        model_inputs = tokenizer(
            batch["noisy"],
            max_length=max_source_length,
            padding="max_length",
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["clean"],
            max_length=max_target_length,
            padding="max_length",
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return datasets.map(
        preprocess,
        batched=True,
        remove_columns=datasets["train"].column_names,
        num_proc=num_proc,
    )


def maybe_overfit_one_batch(
    datasets: DatasetDict,
    batch_size: int,
    steps: Optional[int],
) -> Optional[int]:
    if steps is None:
        return None
    LOGGER.warning("Overfitting on one batch for %d steps (train split truncated).", steps)
    datasets["train"] = datasets["train"].select(range(min(batch_size, len(datasets["train"]))))
    if "valid" in datasets and len(datasets["valid"]) > 0:
        datasets["valid"] = datasets["valid"].select(range(min(batch_size, len(datasets["valid"]))))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ByT5 for OCR post-correction.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--debug_n", type=int, default=None, help="Limit splits to N examples for quick runs.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--overfit_one_batch", type=int, default=None, help="Train on a single batch for N steps.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume training from checkpoint path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    debug_n = args.debug_n if args.debug_n is not None else cfg["data"].get("debug_n")
    datasets = load_processed_datasets(cfg["paths"]["data_dir"], debug_n=debug_n)

    tokenizer = AutoTokenizer.from_pretrained(cfg["training"]["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["training"]["model_name"])

    overfit_steps = args.overfit_one_batch
    if overfit_steps is None and cfg["training"].get("overfit_one_batch"):
        overfit_steps = 50
    max_steps = args.max_steps if args.max_steps is not None else cfg["training"].get("max_steps")

    tokenized = tokenize_datasets(
        datasets,
        tokenizer=tokenizer,
        max_source_length=cfg["training"]["max_source_length"],
        max_target_length=cfg["training"]["max_target_length"],
        num_proc=cfg["data"]["num_proc"],
    )

    overfit_override = maybe_overfit_one_batch(
        tokenized,
        batch_size=cfg["training"]["per_device_train_batch_size"],
        steps=overfit_steps,
    )

    output_dir = cfg["training"]["output_dir"]
    ensure_dir(output_dir)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        run_name=cfg["paths"]["run_name"],
        evaluation_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        logging_steps=cfg["training"]["logging_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        save_steps=cfg["training"]["save_steps"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        max_steps=overfit_override if overfit_override is not None else max_steps if max_steps else -1,
        weight_decay=cfg["training"]["weight_decay"],
        warmup_steps=cfg["training"]["warmup_steps"],
        predict_with_generate=cfg["training"]["predict_with_generate"],
        fp16=cfg["training"]["fp16"] and torch.cuda.is_available(),
        dataloader_num_workers=cfg["training"]["dataloader_num_workers"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    eval_dataset = tokenized["valid"] if "valid" in tokenized else None

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    LOGGER.info("Starting training. fp16=%s cuda_available=%s", training_args.fp16, torch.cuda.is_available())
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    trainer.save_state()

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    if eval_dataset is not None and len(eval_dataset) > 0:
        LOGGER.info("Running evaluation on validation split.")
        eval_metrics = trainer.evaluate(max_length=cfg["training"]["max_target_length"])
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    # Save config snapshot alongside model
    with open(os.path.join(output_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    LOGGER.info("Training complete. Model saved to %s", output_dir)


if __name__ == "__main__":
    main()
