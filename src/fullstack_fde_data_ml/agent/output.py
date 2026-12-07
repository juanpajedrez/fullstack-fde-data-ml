"""Turn the agent's ``RFQOutput`` into the submission JSON written to ``outputs/<rfq_id>.json``.

The submission format (see ``check_submission.py``) differs from ``RFQOutput`` in two ways:

- each line carries ``ridgeline_part_number`` instead of ``expected_part_number``;
- an RFQ the pipeline could not read (the photo, when ``RFQ_USE_OCR=false``) is written as a
  stub: a single line flagged ``"stub"``, with ``needs_review: true`` and the reason in ``note``.
"""

import json
from pathlib import Path

from fullstack_fde_data_ml.config import PROJECT_ROOT
from fullstack_fde_data_ml.schemas import RFQLine, RFQOutput

OUTPUT_DIR = PROJECT_ROOT / "outputs"
STUB_FLAG = "stub"
OCR_STUB_MARKER = "[OCR STUB]"  # what read_image_file returns when OCR is disabled


def _line_to_dict(line: RFQLine) -> dict:
    return {
        "line": line.line,
        "as_written": line.as_written,
        "quantity": line.quantity,
        "unit": line.unit,
        "ridgeline_part_number": line.expected_part_number,
        "match_method": line.match_method,
        "confidence": line.confidence,
        "needs_review": line.needs_review,
        "flags": list(line.flags),
        "note": line.note,
    }


def to_submission(output: RFQOutput) -> dict:
    """Submission JSON for a processed RFQ."""
    return {
        "rfq_id": output.rfq_id,
        "customer_id": output.customer_id,
        "customer_name": output.customer_name,
        "lines": [_line_to_dict(line) for line in output.lines],
        "non_item_rows": list(output.non_item_rows),
    }


def stub_reason(file_name: str, raw_text: str) -> str:
    if OCR_STUB_MARKER in raw_text:
        return (
            f"{file_name} is an image and OCR is disabled (RFQ_USE_OCR=false), so its items "
            "were not read. A person must transcribe it, or rerun with RFQ_USE_OCR=true."
        )
    return f"No line items could be extracted from {file_name}; a person must review it."


def stub_submission(output: RFQOutput, file_name: str, reason: str) -> dict:
    """Submission JSON for an RFQ whose items could not be read: one ``stub`` line."""
    return {
        "rfq_id": output.rfq_id,
        "customer_id": output.customer_id,
        "customer_name": output.customer_name,
        "lines": [
            {
                "line": 1,
                "as_written": f"[{file_name}: not extracted]",
                "quantity": None,
                "unit": None,
                "ridgeline_part_number": None,
                "match_method": None,
                "confidence": 0.0,
                "needs_review": True,
                "flags": [STUB_FLAG],
                "note": reason,
            }
        ],
        "non_item_rows": [],
    }


def write_submission(submission: dict, output_dir: Path = OUTPUT_DIR) -> Path:
    """Write ``<output_dir>/<rfq_id>.json`` (UTF-8, no BOM) and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{submission['rfq_id']}.json"
    path.write_text(json.dumps(submission, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
