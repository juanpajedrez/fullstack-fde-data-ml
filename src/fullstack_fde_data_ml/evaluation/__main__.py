"""CLI: ``python -m fullstack_fde_data_ml.evaluation [--outputs DIR] [--threshold 0.8]``."""

import argparse
from pathlib import Path

from fullstack_fde_data_ml.evaluation.metrics import (
    ANSWER_KEY_DIR,
    DEFAULT_THRESHOLD,
    EVALUATION_DIR,
    OUTPUT_DIR,
    evaluate,
    write_results,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score outputs/ against data/answer_key/.")
    parser.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--answer-key", type=Path, default=ANSWER_KEY_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    results = evaluate(args.outputs, args.answer_key, args.threshold)
    path = write_results(results, args.evaluation_dir)
    print(f"wrote {path}")
    for key in ("threshold", "extraction_accuracy", "match_precision", "match_recall"):
        print(f"  {key:20s} {results[key]}")
    text = results["additional_metrics"]["as_written_text"]
    print(f"  {'as_written chrF':20s} {text['chrf']}  rougeL {text['rougeL_fmeasure']}")


if __name__ == "__main__":
    main()
