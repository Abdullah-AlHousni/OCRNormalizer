import argparse
import json
import logging
import os
from statistics import mean
from typing import Any, Dict, List

import numpy as np


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)


def load_split(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def length_stats(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {"min": 0, "max": 0, "mean": 0, "median": 0}
    return {
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": float(np.median(values)),
    }


def find_bad_rows(rows: List[Dict[str, Any]], max_len: int) -> List[str]:
    bad = []
    for row in rows:
        if len(row.get("noisy", "")) == 0 or len(row.get("clean", "")) == 0:
            bad.append(row.get("uid", ""))
        if len(row.get("noisy", "")) > max_len or len(row.get("clean", "")) > max_len:
            bad.append(row.get("uid", ""))
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick sanity checks for processed data.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "valid", "test"], help="Split to inspect.")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Directory containing JSONL files.")
    parser.add_argument("--max_len", type=int, default=4000, help="Length threshold for flagging rows.")
    parser.add_argument("--n", type=int, default=5, help="Number of samples to print.")
    args = parser.parse_args()

    path = os.path.join(args.data_dir, f"{args.split}.jsonl")
    if not os.path.exists(path):
        LOGGER.error("Split file not found: %s", path)
        return

    rows = load_split(path)
    LOGGER.info("Loaded %d rows from %s", len(rows), path)

    noisy_lengths = [len(r.get("noisy", "")) for r in rows]
    clean_lengths = [len(r.get("clean", "")) for r in rows]
    LOGGER.info("Noisy lengths: %s", length_stats(noisy_lengths))
    LOGGER.info("Clean lengths: %s", length_stats(clean_lengths))

    bad = find_bad_rows(rows, args.max_len)
    LOGGER.info("Flagged %d potential bad rows (empty or too long)", len(bad))

    LOGGER.info("Sample pairs (noisy -> clean):")
    for row in rows[: args.n]:
        noisy = row.get("noisy", "").replace("\n", " ")
        clean = row.get("clean", "").replace("\n", " ")
        LOGGER.info("uid=%s | noisy='%s' | clean='%s'", row.get("uid"), noisy[:200], clean[:200])


if __name__ == "__main__":
    main()
