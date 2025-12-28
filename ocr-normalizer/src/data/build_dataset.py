import argparse
import json
import logging
import os
import random
from statistics import mean
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from datasets import Dataset, DatasetDict, load_dataset


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def choose_uid(row: Dict[str, Any]) -> str:
    uid = row.get("id")
    if uid is None or str(uid).strip() == "":
        uid = row.get("index_id")
    if uid is None or str(uid).strip() == "":
        uid = row.get("__index_level_0__")
    return str(uid)


def valid_example(row: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    noisy = row.get("text") or ""
    clean = row.get("corrected_text") or ""
    if len(noisy.strip()) == 0 or len(clean.strip()) == 0:
        return False
    if len(noisy) > cfg["data"]["max_noisy_length"] or len(clean) > cfg["data"]["max_clean_length"]:
        return False
    word_count = row.get("word_count")
    if word_count is not None:
        try:
            if int(word_count) < cfg["data"]["min_word_count"]:
                return False
        except (TypeError, ValueError):
            pass
    return True


def canonicalize_row(row: Dict[str, Any], source_tag: str) -> Dict[str, Any]:
    return {
        "uid": choose_uid(row),
        "source": source_tag,
        "noisy": row.get("text", ""),
        "clean": row.get("corrected_text", ""),
        "meta": {
            "date": row.get("date"),
            "edition": row.get("edition"),
            "page": row.get("page"),
            "file_name": row.get("file_name"),
            "word_count": row.get("word_count"),
        },
    }


def dataset_stats(dataset: Dataset) -> Dict[str, Any]:
    lengths = [len(x) for x in dataset["noisy"]]
    clean_lengths = [len(x) for x in dataset["clean"]]
    return {
        "count": len(dataset),
        "noisy_length": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": mean(lengths) if lengths else 0,
            "median": float(np.median(lengths)) if lengths else 0,
        },
        "clean_length": {
            "min": min(clean_lengths) if clean_lengths else 0,
            "max": max(clean_lengths) if clean_lengths else 0,
            "mean": mean(clean_lengths) if clean_lengths else 0,
            "median": float(np.median(clean_lengths)) if clean_lengths else 0,
        },
    }


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def prepare_splits(raw: DatasetDict, cfg: Dict[str, Any]) -> Dict[str, Dataset]:
    splits: Dict[str, Dataset] = {}
    seed = cfg["seed"]
    if "train" in raw:
        train_ds = raw["train"]
        if "validation" in raw:
            valid_ds = raw["validation"]
        else:
            LOGGER.info("Validation split missing; creating %.2f%% split from train", cfg["data"]["val_split"] * 100)
            split = train_ds.train_test_split(test_size=cfg["data"]["val_split"], seed=seed, shuffle=True)
            train_ds = split["train"]
            valid_ds = split["test"]
        splits["train"] = train_ds
        splits["valid"] = valid_ds
    if "test" in raw:
        splits["test"] = raw["test"]
    elif "test" not in splits:
        splits["test"] = Dataset.from_dict(
            {
                "text": [],
                "corrected_text": [],
                "id": [],
                "index_id": [],
                "__index_level_0__": [],
                "date": [],
                "edition": [],
                "page": [],
                "file_name": [],
                "word_count": [],
            }
        )
    return splits


def apply_filters(dataset: Dataset, cfg: Dict[str, Any]) -> Dataset:
    return dataset.filter(lambda row: valid_example(row, cfg), num_proc=cfg["data"]["num_proc"])


def to_canonical(dataset: Dataset, cfg: Dict[str, Any]) -> Dataset:
    source_tag = cfg["data"]["source_tag"]
    return dataset.map(
        lambda row: canonicalize_row(row, source_tag),
        remove_columns=dataset.column_names,
    )


def limit_debug(dataset: Dataset, debug_n: Optional[int]) -> Dataset:
    if debug_n is not None:
        return dataset.select(range(min(debug_n, len(dataset))))
    return dataset


def write_jsonl(dataset: Dataset, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    if len(dataset) == 0:
        with open(path, "w", encoding="utf-8") as f:
            pass
        return
    dataset.to_json(path, orient="records", lines=True, force_ascii=False)


def save_report(report: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical dataset from Hugging Face source.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    LOGGER.info("Loading dataset %s", cfg["data"]["dataset_name"])
    raw_ds: DatasetDict = load_dataset(cfg["data"]["dataset_name"])
    splits = prepare_splits(raw_ds, cfg)

    debug_n = cfg["data"].get("debug_n")
    report: Dict[str, Any] = {"seed": cfg["seed"], "splits": {}}

    for split_name, dataset in splits.items():
        LOGGER.info("Processing split=%s", split_name)
        raw_count = len(dataset)
        filtered = apply_filters(dataset, cfg)
        canonical = to_canonical(filtered, cfg)
        canonical = limit_debug(canonical, debug_n)
        out_path = os.path.join(cfg["paths"]["data_dir"], f"{split_name}.jsonl")
        write_jsonl(canonical, out_path)
        report["splits"][split_name] = {
            "raw_count": raw_count,
            "kept_count": len(canonical),
            "stats": dataset_stats(canonical),
            "output_path": out_path,
        }
        LOGGER.info("Finished split=%s raw=%s kept=%s -> %s", split_name, raw_count, len(canonical), out_path)

    save_report(report, cfg["paths"]["data_report"])
    LOGGER.info("Saved data report to %s", cfg["paths"]["data_report"])


if __name__ == "__main__":
    main()
