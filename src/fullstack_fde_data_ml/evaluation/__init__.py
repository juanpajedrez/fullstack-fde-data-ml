"""Evaluation of ``outputs/`` against ``data/answer_key/`` (the only reader of the answer key)."""

from fullstack_fde_data_ml.evaluation.metrics import (
    ANSWER_KEY_DIR,
    DEFAULT_THRESHOLD,
    EVALUATION_DIR,
    OUTPUT_DIR,
    align_lines,
    evaluate,
    text_metrics,
    write_results,
)

__all__ = [
    "ANSWER_KEY_DIR",
    "DEFAULT_THRESHOLD",
    "EVALUATION_DIR",
    "OUTPUT_DIR",
    "align_lines",
    "evaluate",
    "text_metrics",
    "write_results",
]
