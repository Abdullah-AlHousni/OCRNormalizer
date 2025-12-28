# OCR Normalizer (ByT5 Track A)

Minimal, debuggable pipeline for OCR post-correction on `PleIAs/Post-OCR-Correction` using ByT5-small.

## Setup
- Python 3.10+ recommended.
- Install deps: `pip install -r requirements.txt`

## Config
- Single config at `configs/base.yaml` controls dataset paths, filtering, and train/eval hyperparams.
- Adjust `training.output_dir` / `paths.run_name` to keep runs organized.

## Data build
Converts the HF dataset to canonical JSONL under `data/processed/{train,valid,test}.jsonl` and writes a report to `runs/data_report.json`.
```
python -m src.data.build_dataset --config configs/base.yaml
```

## Sanity checks
Inspect processed splits for lengths and quick samples:
```
python -m src.data.sanity_checks --split train --n 5
```
Options: `--max_len` to flag long rows, `--data_dir` to point elsewhere.

## Train
Finetune `google/byt5-small` with seq2seq trainer (mixed precision when CUDA is available).
```
python -m src.train.train_byt5 --config configs/base.yaml
```
Useful switches:
- `--debug_n 200` limit dataset size for quick runs.
- `--max_steps 100` shorten training.
- `--overfit_one_batch 50` train on a single batch for N steps to debug loss behavior.

## Evaluate
Compute CER/WER and dump qualitative samples to `runs/<run>/eval/`.
```
python -m src.eval.evaluate --config configs/base.yaml --checkpoint runs/byt5-small-baseline --split valid
```
Add `--debug_n` to cap eval size. Prints a few predictions to stdout.

## Inference
Correct a single string:
```
python -m src.infer.predict --config configs/base.yaml --checkpoint runs/byt5-small-baseline --text "noisy ocr text here"
```
Or run on a file (one example per line):
```
python -m src.infer.predict --checkpoint runs/byt5-small-baseline --input_file demo.txt --output_file demo_corrected.txt
```

## Layout
- `configs/` single YAML config.
- `src/data/` dataset builder + sanity scripts.
- `src/train/` training entrypoint.
- `src/eval/` metrics + sample dump.
- `src/infer/` CLI for predictions.
- `data/processed/` canonical JSONL outputs.
- `runs/` reports, checkpoints, eval artifacts.

## Notes
- Uses deterministic seeds from config.
- Gradient accumulation + small batch defaults for limited VRAM.
- Mixed precision auto-disabled on CPU.
