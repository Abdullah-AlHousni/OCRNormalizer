import argparse
import json
import logging
import os
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from datasets import Dataset, DatasetDict, load_dataset
from jiwer import cer, wer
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


def load_processed_dataset(data_dir: str, split: str, debug_n: int | None = None) -> Dataset:
    path = os.path.join(data_dir, f"{split}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    dataset = load_dataset("json", data_files={split: path})[split]
    if debug_n is not None:
        dataset = dataset.select(range(min(debug_n, len(dataset))))
    return dataset


def tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer, max_source_length: int, max_target_length: int) -> Dataset:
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

    return dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names,
    )


def decode_predictions(predictions: np.ndarray, tokenizer: AutoTokenizer) -> List[str]:
    return tokenizer.batch_decode(predictions, skip_special_tokens=True)


def compute_metrics(labels: List[str], preds: List[str]) -> Dict[str, float]:
    return {"wer": wer(labels, preds), "cer": cer(labels, preds)}


def dump_samples(rows: List[Dict[str, Any]], preds: List[str], out_path: str, k: int = 50) -> None:
    ensure_dir(os.path.dirname(out_path))
    subset_size = min(k, len(rows))
    indices = random.sample(range(len(rows)), subset_size) if subset_size else []
    with open(out_path, "w", encoding="utf-8") as f:
        for idx in indices:
            row = {
                "uid": rows[idx].get("uid"),
                "noisy": rows[idx].get("noisy"),
                "clean": rows[idx].get("clean"),
                "pred": preds[idx],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ByT5 checkpoint on OCR data.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Config YAML path.")
    parser.add_argument("--checkpoint", type=str, required=False, help="Model checkpoint directory.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"], help="Split to evaluate.")
    parser.add_argument("--debug_n", type=int, default=None, help="Limit evaluation to N examples.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    checkpoint = args.checkpoint or cfg["training"]["output_dir"]
    data_dir = cfg["paths"]["data_dir"]
    debug_n = args.debug_n if args.debug_n is not None else cfg["data"].get("debug_n")

    LOGGER.info("Loading data split=%s", args.split)
    dataset = load_processed_dataset(data_dir, args.split, debug_n=debug_n)
    raw_rows = dataset.to_list()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)

    tokenized = tokenize_dataset(
        dataset,
        tokenizer,
        max_source_length=cfg["training"]["max_source_length"],
        max_target_length=cfg["training"]["max_target_length"],
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(checkpoint, "eval_tmp"),
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        predict_with_generate=True,
        fp16=cfg["training"]["fp16"] and torch.cuda.is_available(),
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        eval_dataset=tokenized,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    LOGGER.info("Running evaluation predictions...")
    predictions_output = trainer.predict(tokenized, max_length=cfg["inference"]["max_target_length"])
    preds = decode_predictions(predictions_output.predictions, tokenizer)
    labels = [row["clean"] for row in raw_rows]

    metrics = compute_metrics(labels, preds)
    LOGGER.info("Evaluation metrics: %s", metrics)

    # Print a few predictions for quick inspection
    for idx in range(min(5, len(preds))):
        LOGGER.info("Sample %d | noisy='%s' | clean='%s' | pred='%s'", idx, raw_rows[idx]["noisy"][:120], labels[idx][:120], preds[idx][:120])

    eval_dir = os.path.join(checkpoint, "eval")
    ensure_dir(eval_dir)
    metrics_path = os.path.join(eval_dir, f"{args.split}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    sample_dump_path = os.path.join(eval_dir, f"{args.split}_samples.jsonl")
    dump_samples(raw_rows, preds, sample_dump_path, k=cfg["evaluation"]["num_samples_for_dump"])

    LOGGER.info("Saved metrics to %s", metrics_path)
    LOGGER.info("Saved qualitative samples to %s", sample_dump_path)


if __name__ == "__main__":
    main()
