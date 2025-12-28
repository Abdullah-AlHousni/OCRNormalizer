import argparse
import logging
import os
from typing import List

import torch
import yaml
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(checkpoint: str):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    LOGGER.info("Loaded checkpoint from %s (device=%s)", checkpoint, device)
    return model, tokenizer, device


def generate_predictions(
    model,
    tokenizer,
    device,
    texts: List[str],
    max_source_length: int,
    max_target_length: int,
) -> List[str]:
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_source_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_target_length,
            num_beams=4,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained ByT5 checkpoint.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint directory.")
    parser.add_argument("--text", type=str, default=None, help="Single text string to correct.")
    parser.add_argument("--input_file", type=str, default=None, help="File containing one noisy example per line.")
    parser.add_argument("--output_file", type=str, default=None, help="Optional path to write corrected lines.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint = args.checkpoint or cfg["training"]["output_dir"]

    if args.text is None and args.input_file is None:
        parser.error("Provide --text or --input_file.")

    texts: List[str] = []
    if args.text:
        texts.append(args.text)
    if args.input_file:
        if not os.path.exists(args.input_file):
            parser.error(f"Input file not found: {args.input_file}")
        with open(args.input_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line:
                    texts.append(line)

    model, tokenizer, device = load_model(checkpoint)
    preds = generate_predictions(
        model,
        tokenizer,
        device,
        texts,
        max_source_length=cfg["inference"]["max_source_length"],
        max_target_length=cfg["inference"]["max_target_length"],
    )

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            for pred in preds:
                f.write(pred + "\n")
        LOGGER.info("Wrote %d predictions to %s", len(preds), args.output_file)
    else:
        for src, pred in zip(texts, preds):
            print(f"NOISY: {src}")
            print(f"PRED : {pred}")
            print("---")


if __name__ == "__main__":
    main()
