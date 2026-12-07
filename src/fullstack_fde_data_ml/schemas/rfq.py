"""Output schema for RFQ extraction, modeled on ``data/answer_key/*.json``."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# Ridgeline units of measure, as used in data/products.csv
Unit = Literal["EA", "BX", "PK", "CS", "RL", "PR", "FT"]

# How a requested line was resolved to a Ridgeline part number
MatchMethod = Literal["ridgeline_part_number", "cross_reference", "description"]

# Issues that must be surfaced instead of guessed
Flag = Literal["needs_human_review", "discontinued_replaced", "not_carried"]


class RFQLine(BaseModel):
    """One requested item in the RFQ."""

    line: int = Field(description="1-based position of the item in the RFQ, in the order written.")
    as_written: str = Field(description="The item text exactly as the customer wrote it.")
    quantity: int = Field(description="Requested quantity, in the Ridgeline unit given in `unit`.")
    unit: Unit = Field(
        description="Ridgeline unit of measure (EA, BX, PK, CS, RL, PR, FT). "
        "Map customer units to these, e.g. 'boxes' -> BX, 'cases' -> CS, a 5 gal pail -> EA."
    )
    expected_part_number: str | None = Field(
        default=None,
        description="Matched Ridgeline part number (RLxxxxxx). Null when the item cannot be "
        "matched with confidence or Ridgeline does not carry it.",
    )
    match_method: MatchMethod | None = Field(
        default=None,
        description="ridgeline_part_number: customer gave an RL number; cross_reference: "
        "competitor number found in the cross-reference sheet; description: matched from the "
        "item description. Null when there is no match.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence from 0 to 1 that quantity, unit and part number are all "
        "correct. Use high values (>0.9) only for exact RL or cross-reference matches; "
        "lower values for description matches or inferred units.",
    )
    needs_review: bool = Field(
        description="True when a human should check this line before quoting: any flag is "
        "set, the match is uncertain, or confidence is low.",
    )
    flags: list[Flag] = Field(
        default_factory=list,
        description="needs_human_review: ambiguous or depends on unavailable context; "
        "discontinued_replaced: matched part is discontinued and its replacement is used; "
        "not_carried: Ridgeline does not sell this item. Empty when the line is clean.",
    )
    note: str | None = Field(
        default=None,
        description="Short explanation for anything non-obvious: substitutions, unit "
        "conversions, references to other lines, or why the line is flagged.",
    )

    @model_validator(mode="after")
    def _flags_force_review(self) -> "RFQLine":
        # A flagged line always needs review, whatever the model said.
        if self.flags:
            self.needs_review = True
        return self


class RFQOutput(BaseModel):
    """Structured result of processing one RFQ."""

    rfq_id: str = Field(description="Identifier of the RFQ, e.g. the source file stem 'rfq_01_email'.")
    customer_id: str | None = Field(
        default=None, description="Ridgeline customer id (e.g. C1003), null if not identified."
    )
    customer_name: str | None = Field(
        default=None, description="Customer company name as known to Ridgeline."
    )
    lines: list[RFQLine] = Field(description="Every requested item, in order.")
    non_item_rows: list[str] = Field(
        default_factory=list,
        description="Rows or text that look like part of the list but are not items "
        "(delivery notes, instructions, comments).",
    )
