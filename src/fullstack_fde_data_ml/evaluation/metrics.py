"""Score ``outputs/<rfq_id>.json`` against ``data/answer_key/<rfq_id>.json``.

Only this module reads the answer key; the pipeline never does.

Line alignment
    Predicted and expected lines are paired greedily by ``as_written`` similarity (with a
    bonus for the same line number), so an extra or missing line does not shift every
    pair after it. Pairs below ``MIN_ALIGN_SIMILARITY`` stay unpaired.

Headline metrics (all in [0, 1], computed over every line of every answer-keyed RFQ)
    threshold
        Confidence a matched line needs to count as an automatic match (quoted without
        review). Default 0.8.
    extraction_accuracy
        Correctly extracted lines / (expected lines + unpaired predicted lines).
        Correct = paired with an expected line and same quantity and unit. Spurious
        predicted lines count against it.
    match_precision
        Of the predicted lines with a part number and confidence >= threshold, the share
        whose part number is the expected one (spurious lines count as wrong).
    match_recall
        Of the expected lines that have a part number, the share whose paired prediction
        has that part number with confidence >= threshold.

``additional_metrics`` holds the same numbers without the threshold, per-RFQ results, a
threshold sweep, field accuracies (customer, method, flags, unit, quantity, needs_review)
and torchmetrics chrF / ROUGE on ``as_written`` of paired lines.
"""

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from torchmetrics.text import CHRFScore, ROUGEScore

from fullstack_fde_data_ml.config import DATA_DIR, PROJECT_ROOT

ANSWER_KEY_DIR = DATA_DIR / "answer_key"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
DEFAULT_THRESHOLD = 0.8
MIN_ALIGN_SIMILARITY = 0.35
SWEEP = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


# --------------------------------------------------------------------------- loading
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def part_number(line: dict) -> str | None:
    """Submission lines use ``ridgeline_part_number``; answer-key lines ``expected_part_number``."""
    return line.get("ridgeline_part_number", line.get("expected_part_number"))


def item_lines(output: dict) -> list[dict]:
    """Lines that are real items (drops the ``stub`` placeholder line)."""
    return [l for l in output.get("lines", []) if "stub" not in (l.get("flags") or [])]


# --------------------------------------------------------------------------- alignment
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def text_similarity(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    if a in b or b in a:  # "APX-BB-6206ZZ" vs "APX-BB-6206ZZ Ball bearing 6206 ZZ"
        ratio = max(ratio, 0.9)
    return ratio


@dataclass
class Pair:
    expected: dict | None
    predicted: dict | None
    similarity: float = 0.0


def align_lines(expected: list[dict], predicted: list[dict]) -> list[Pair]:
    """Greedy one-to-one pairing by as_written similarity (+0.1 for the same line number)."""
    candidates = []
    for i, e in enumerate(expected):
        for j, p in enumerate(predicted):
            sim = text_similarity(e.get("as_written"), p.get("as_written"))
            bonus = 0.1 if e.get("line") == p.get("line") else 0.0
            if sim >= MIN_ALIGN_SIMILARITY:
                candidates.append((sim + bonus, sim, i, j))
    candidates.sort(reverse=True)
    used_e, used_p, pairs = set(), set(), []
    for _, sim, i, j in candidates:
        if i in used_e or j in used_p:
            continue
        used_e.add(i)
        used_p.add(j)
        pairs.append(Pair(expected[i], predicted[j], sim))
    pairs += [Pair(e, None) for i, e in enumerate(expected) if i not in used_e]
    pairs += [Pair(None, p) for j, p in enumerate(predicted) if j not in used_p]
    return pairs


# --------------------------------------------------------------------------- counting
def _ratio(num: float, den: float) -> float:
    """num / den, or 1.0 when there is nothing to count (no claims = no wrong claims)."""
    return round(num / den, 4) if den else 1.0


def _confident(line: dict, threshold: float) -> bool:
    return part_number(line) is not None and float(line.get("confidence") or 0.0) >= threshold


def match_counts(pairs: list[Pair], threshold: float) -> dict:
    """Counts behind precision / recall at one threshold (threshold 0 = any part number)."""
    claimed = correct_claims = expected_parts = recalled = 0
    for pair in pairs:
        e, p = pair.expected, pair.predicted
        if p is not None and _confident(p, threshold):
            claimed += 1
            if e is not None and part_number(p) == part_number(e):
                correct_claims += 1
        if e is not None and part_number(e) is not None:
            expected_parts += 1
            if p is not None and _confident(p, threshold) and part_number(p) == part_number(e):
                recalled += 1
    return {
        "claimed": claimed,
        "correct_claims": correct_claims,
        "expected_parts": expected_parts,
        "recalled": recalled,
    }


def _pr(counts: dict) -> dict:
    return {
        "precision": _ratio(counts["correct_claims"], counts["claimed"]),
        "recall": _ratio(counts["recalled"], counts["expected_parts"]),
    }


def field_counts(pairs: list[Pair]) -> dict:
    """Per-field agreement on paired lines, plus the extraction-accuracy counts."""
    paired = [p for p in pairs if p.expected is not None and p.predicted is not None]
    n_expected = sum(p.expected is not None for p in pairs)
    n_spurious = sum(p.expected is None for p in pairs)

    def agree(fn) -> int:
        return sum(bool(fn(p.expected, p.predicted)) for p in paired)

    extracted_ok = agree(lambda e, p: e["quantity"] == p.get("quantity") and e["unit"] == p.get("unit"))
    return {
        "expected_lines": n_expected,
        "predicted_lines": len(paired) + n_spurious,
        "paired_lines": len(paired),
        "missed_lines": n_expected - len(paired),
        "spurious_lines": n_spurious,
        "extracted_ok": extracted_ok,
        "quantity_ok": agree(lambda e, p: e["quantity"] == p.get("quantity")),
        "unit_ok": agree(lambda e, p: e["unit"] == p.get("unit")),
        "part_ok": agree(lambda e, p: part_number(e) == part_number(p)),
        "method_ok": agree(lambda e, p: e.get("match_method") == p.get("match_method")),
        "flags_ok": agree(lambda e, p: sorted(e.get("flags") or []) == sorted(p.get("flags") or [])),
        # A line should go to review when the answer key flags it.
        "review_ok": agree(lambda e, p: bool(e.get("flags")) == bool(p.get("needs_review"))),
    }


def _field_scores(c: dict) -> dict:
    paired = c["paired_lines"]
    return {
        "extraction_accuracy": _ratio(c["extracted_ok"], c["expected_lines"] + c["spurious_lines"]),
        "line_recall": _ratio(paired, c["expected_lines"]),
        "line_precision": _ratio(paired, c["predicted_lines"]),
        **{f"{k[:-3]}_accuracy": _ratio(c[k], paired)
           for k in ("quantity_ok", "unit_ok", "part_ok", "method_ok", "flags_ok", "review_ok")},
    }


# --------------------------------------------------------------------------- text metrics
def text_metrics(pairs: list[Pair]) -> dict:
    """torchmetrics chrF and ROUGE of predicted vs expected ``as_written`` on paired lines."""
    paired = [p for p in pairs if p.expected is not None and p.predicted is not None]
    if not paired:
        return {"chrf": 0.0, **{f"{k}_fmeasure": 0.0 for k in ROUGE_KEYS}, "n_pairs": 0}
    preds = [str(p.predicted.get("as_written") or "") for p in paired]
    targets = [str(p.expected.get("as_written") or "") for p in paired]
    chrf = CHRFScore()(preds, [[t] for t in targets])
    rouge = ROUGEScore(rouge_keys=ROUGE_KEYS)(preds, targets)
    return {
        "chrf": round(float(chrf), 4),
        **{f"{k}_fmeasure": round(float(rouge[f"{k}_fmeasure"]), 4) for k in ROUGE_KEYS},
        "n_pairs": len(paired),
    }


# --------------------------------------------------------------------------- driver
def _sum(dicts: list[dict]) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def evaluate(
    output_dir: Path = OUTPUT_DIR,
    answer_key_dir: Path = ANSWER_KEY_DIR,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Evaluate every RFQ that has an answer key; returns the ``results.json`` dict."""
    per_rfq, all_pairs, fields, matches = {}, [], [], []
    customer_ok = 0
    key_files = sorted(answer_key_dir.glob("*.json"))
    for key_path in key_files:
        key = load_json(key_path)
        rfq_id = key["rfq_id"]
        out_path = output_dir / f"{rfq_id}.json"
        output = load_json(out_path) if out_path.is_file() else {"lines": []}
        pairs = align_lines(key["lines"], item_lines(output))
        all_pairs += pairs

        fc, mc = field_counts(pairs), match_counts(pairs, threshold)
        fields.append(fc)
        matches.append(mc)
        same_customer = output.get("customer_id") == key.get("customer_id")
        customer_ok += same_customer
        per_rfq[rfq_id] = {
            "output_found": out_path.is_file(),
            "customer_id_ok": same_customer,
            **_field_scores(fc),
            "match_precision": _pr(mc)["precision"],
            "match_recall": _pr(mc)["recall"],
            **{f"as_written_{k}": v for k, v in text_metrics(pairs).items() if k != "n_pairs"},
            "counts": {**fc, **mc},
            "lines": [
                {
                    "expected_line": p.expected and p.expected["line"],
                    "predicted_line": p.predicted and p.predicted["line"],
                    "as_written_similarity": round(p.similarity, 3),
                    "expected_part": p.expected and part_number(p.expected),
                    "predicted_part": p.predicted and part_number(p.predicted),
                    "confidence": p.predicted and p.predicted.get("confidence"),
                    "expected_flags": p.expected and p.expected.get("flags"),
                    "predicted_flags": p.predicted and p.predicted.get("flags"),
                }
                for p in pairs
            ],
        }

    total_fields, total_matches = _sum(fields), _sum(matches)
    scores = _field_scores(total_fields)
    headline = _pr(total_matches)
    return {
        "threshold": threshold,
        "extraction_accuracy": scores["extraction_accuracy"],
        "match_precision": headline["precision"],
        "match_recall": headline["recall"],
        "additional_metrics": {
            "rfqs_evaluated": [p.stem for p in key_files],
            "customer_id_accuracy": _ratio(customer_ok, len(key_files)),
            **{k: v for k, v in scores.items() if k != "extraction_accuracy"},
            "match_precision_any_confidence": _pr(match_counts(all_pairs, 0.0))["precision"],
            "match_recall_any_confidence": _pr(match_counts(all_pairs, 0.0))["recall"],
            "threshold_sweep": {
                str(t): _pr(match_counts(all_pairs, t)) for t in SWEEP
            },
            "as_written_text": text_metrics(all_pairs),
            "counts": {**total_fields, **total_matches},
            "per_rfq": per_rfq,
            "definitions": {
                "extraction_accuracy": "lines with correct quantity and unit / (expected lines + spurious predicted lines)",
                "match_precision": "correct part numbers / predicted lines with a part number and confidence >= threshold",
                "match_recall": "expected part numbers predicted with confidence >= threshold / expected lines with a part number",
                "as_written_text": "torchmetrics CHRFScore and ROUGEScore (F-measure) on as_written of paired lines",
                "alignment": "greedy pairing by as_written similarity, +0.1 bonus for the same line number",
            },
        },
    }


def write_results(results: dict, evaluation_dir: Path = EVALUATION_DIR) -> Path:
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    path = evaluation_dir / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path
