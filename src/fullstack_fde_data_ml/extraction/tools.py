"""Tools that return the raw text of an RFQ file in ``data/rfqs``, one per file type.

Each tool takes a file name (e.g. ``rfq_01_email.txt``) and returns plain text for the
extraction LLM. Heavy libraries (unstructured, doctr/torch) are imported inside the
tool that needs them, so loading this module stays fast.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

from fullstack_fde_data_ml.config import RFQ_DIR, OcrEngine, get_settings

# Keep Unstructured's promotional banner out of the tool output.
os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")

TEXT_SUFFIXES ={".txt", ".eml", ".md"}
PDF_SUFFIXES = {".pdf"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _guard_msys_libmagic() -> None:
    """Stop python-magic from loading Git-for-Windows' MSYS libmagic, which crashes Python.

    When Git Bash's ``usr/bin`` is on PATH, python-magic finds ``msys-magic-1.dll`` and the
    process dies with an access violation as soon as Unstructured imports ``magic``.
    Unstructured treats a failed ``import magic`` as "libmagic unavailable" and falls back,
    and these tools call the partitioner for a known type, so nothing is lost.
    """
    if sys.platform != "win32" or "magic" in sys.modules:
        return
    from ctypes.util import find_library

    native = ("magic", "libmagic", "magic1", "libmagic-1")
    if not any(find_library(n) for n in native) and find_library("msys-magic-1"):
        sys.modules["magic"] = None  # makes `import magic` raise ImportError


def _resolve(file_name: str, allowed: set[str]) -> Path:
    """Return the path of ``file_name`` inside the RFQ folder, refusing anything outside it."""
    rfq_dir = RFQ_DIR.resolve()
    path = (rfq_dir / Path(file_name).name).resolve()
    if path.parent != rfq_dir:
        raise ValueError(f"{file_name!r} is not inside {rfq_dir}")
    if not path.is_file():
        raise FileNotFoundError(f"No file named {path.name!r} in {rfq_dir}")
    if path.suffix.lower() not in allowed:
        raise ValueError(
            f"{path.name!r} has type {path.suffix!r}; this tool reads {sorted(allowed)}"
        )
    return path


@tool
def read_text_file(file_name: str) -> str:
    """Read a plain-text RFQ (email body, forwarded chain, .txt/.eml) and return it unchanged.

    Args:
        file_name: File name in the RFQ folder, e.g. "rfq_01_email.txt".
    """
    path = _resolve(file_name, TEXT_SUFFIXES)
    return path.read_text(encoding="utf-8", errors="replace")


@tool
def read_pdf_file(file_name: str) -> str:
    """Extract the text of a PDF RFQ with Unstructured, keeping the reading order of its elements.

    Args:
        file_name: File name in the RFQ folder, e.g. "rfq_02_clearwater.pdf".
    """
    _guard_msys_libmagic()
    from unstructured.partition.pdf import partition_pdf

    path = _resolve(file_name, PDF_SUFFIXES)
    # "fast" reads the embedded text layer (pdfminer); no OCR for digital PDFs.
    elements = partition_pdf(filename=str(path), strategy="fast")
    return _join_elements_by_row(elements)


def _join_elements_by_row(elements, y_tolerance: float = 3.0) -> str:
    """Rebuild visual lines: elements whose tops align are one row, read left to right.

    Unstructured returns table cells as separate elements; without this a table's columns
    would come out one cell per line and lose which quantity belongs to which item.
    """
    boxes = []
    for el in elements:
        text = (el.text or "").strip()
        coords = getattr(el.metadata, "coordinates", None)
        if not text:
            continue
        if coords is None or not coords.points:
            boxes.append((float("inf"), 0.0, getattr(el.metadata, "page_number", 1) or 1, text))
            continue
        xs = [p[0] for p in coords.points]
        ys = [p[1] for p in coords.points]
        boxes.append((min(ys), min(xs), getattr(el.metadata, "page_number", 1) or 1, text))

    boxes.sort(key=lambda b: (b[2], b[0], b[1]))
    rows: list[list[tuple[float, str]]] = []
    last_key: tuple[int, float] | None = None
    for top, left, page, text in boxes:
        if last_key and page == last_key[0] and abs(top - last_key[1]) <= y_tolerance:
            rows[-1].append((left, text))
        else:
            rows.append([(left, text)])
            last_key = (page, top)
    return "\n".join(" | ".join(t for _, t in sorted(row)) for row in rows)


@tool
def read_excel_file(file_name: str) -> str:
    """Read every sheet of an Excel RFQ and return its non-empty rows as text.

    Each row is written as `row <n>: <cell> | <cell> | ...` with its Excel row number, so
    header rows, item rows and notes (e.g. delivery instructions) stay distinguishable.
    Empty cells inside a row are kept as empty slots so columns stay aligned with the header.

    Args:
        file_name: File name in the RFQ folder, e.g. "rfq_03_tricounty.xlsx".
    """
    import pandas as pd

    path = _resolve(file_name, EXCEL_SUFFIXES)
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
    parts: list[str] = []
    for sheet_name, df in sheets.items():
        parts.append(f"## sheet: {sheet_name}")
        for idx, row in df.iterrows():
            cells = ["" if pd.isna(v) else str(v).strip() for v in row]
            while cells and not cells[-1]:
                cells.pop()
            if any(cells):
                parts.append(f"row {int(idx) + 1}: " + " | ".join(cells))
    return "\n".join(parts)


@lru_cache(maxsize=1)
def _doctr_predictor():
    """Load the doctr model once per process (downloads weights on first use)."""
    from doctr.models import ocr_predictor

    return ocr_predictor(det_arch="fast_base", reco_arch="crnn_vgg16_bn", pretrained=True)


def _ocr_doctr(path: Path) -> str:
    from doctr.io import DocumentFile

    doc = DocumentFile.from_images(str(path))
    return _doctr_predictor()(doc).render()


def _ocr_tesseract(path: Path) -> str:
    _guard_msys_libmagic()
    from unstructured.partition.image import partition_image

    tesseract_cmd = get_settings().tesseract_cmd
    if tesseract_cmd:
        import unstructured_pytesseract

        unstructured_pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    elements = partition_image(filename=str(path), strategy="ocr_only", languages=["eng"])
    return "\n".join(el.text for el in elements if el.text and el.text.strip())


@tool
def read_image_file(file_name: str, ocr_engine: OcrEngine | None = None) -> str:
    """OCR an image RFQ (photo or scan of a list, .png/.jpg/...) and return the recognised text.

    OCR output can contain misread characters; treat odd tokens with care. If the text
    looks poor, you may call this tool again with the other engine.

    Args:
        file_name: File name in the RFQ folder, e.g. "rfq_04_handwritten.png".
        ocr_engine: "doctr" (fast_base detection + crnn_vgg16_bn recognition) or
            "tesseract" (Unstructured partition_image, strategy "ocr_only").
            Leave empty to use the engine configured in RFQ_OCR_ENGINE.
    """
    path = _resolve(file_name, IMAGE_SUFFIXES)
    settings = get_settings()
    if not settings.rfq_use_ocr:
        return (
            f"[OCR STUB] OCR is disabled (RFQ_USE_OCR=false), so the text of {path.name} "
            "was not read. Do not invent line items: return no lines and note that the "
            "image needs OCR or human review."
        )
    engine = ocr_engine or settings.rfq_ocr_engine
    text = _ocr_doctr(path) if engine == "doctr" else _ocr_tesseract(path)
    return f"[OCR engine: {engine}]\n{text}"


EXTRACTION_TOOLS = [read_text_file, read_pdf_file, read_excel_file, read_image_file]
