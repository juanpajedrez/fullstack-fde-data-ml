"""System prompts for the LLM nodes, one module per node."""

from fullstack_fde_data_ml.prompts.extraction import EXTRACTION_SYSTEM_PROMPT
from fullstack_fde_data_ml.prompts.validation import VALIDATION_SYSTEM_PROMPT

__all__ = ["EXTRACTION_SYSTEM_PROMPT", "VALIDATION_SYSTEM_PROMPT"]
