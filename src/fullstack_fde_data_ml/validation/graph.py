"""LangGraph validation step: check an extracted ``RFQOutput`` against the Ridgeline data.

    START -> catalog_match_node -> (lines left?) -> validation_node <-> validation_tool_node
                     |                                  |
                     +----------------> END <-----------+

- ``catalog_match_node`` (no LLM): resolves the customer, written Ridgeline part numbers and
  competitor numbers found in ``cross_reference.csv``; follows discontinued -> replacement
  links and sets the unit from ``products.csv``.
- ``validation_node`` (LLM + ``VALIDATION_TOOLS``): only for the lines still unresolved, plus
  exact matches that extraction had flagged (sent as PROPOSED, to confirm or keep flagged). It
  searches the catalog by description and answers with ``LineDecisions``: matched,
  ambiguous (needs_human_review) or not_carried. Every part number it picks is re-checked.

The result is written to ``state["validated_output"]``; ``state["rfq_output"]`` (the
extraction) is left untouched so the two can be compared.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, ValidationError

from fullstack_fde_data_ml.prompts import VALIDATION_SYSTEM_PROMPT
from fullstack_fde_data_ml.schemas import MatchMethod, RFQLine, RFQOutput
from fullstack_fde_data_ml.validation import catalog
from fullstack_fde_data_ml.validation.tools import (
    lookup_cross_reference,
    lookup_product,
    search_products,
)

CATALOG_MATCH_NODE = "catalog_match_node"
VALIDATION_NODE = "validation_node"
VALIDATION_TOOL_NODE = "validation_tool_node"
MESSAGES_KEY = "validation_messages"

# A line below this confidence is sent to human review even without a flag.
REVIEW_THRESHOLD = 0.75
# Tool-calling turns the LLM gets before it must answer.
MAX_LLM_TURNS = 8

CONFIDENCE = {
    "ridgeline_part_number": 0.98,
    "cross_reference": 0.95,
    "cross_reference_with_note": 0.8,
    "description_cap": 0.9,
    "unit_changed_penalty": 0.05,
}

# Tools the LLM may call; customers are resolved deterministically.
LLM_TOOLS = [search_products, lookup_product, lookup_cross_reference]


# --------------------------------------------------------------------------- state
class ValidationState(TypedDict, total=False):
    """Input: ``rfq_output`` (+ ``raw_text``). Output: ``validated_output``."""

    rfq_output: RFQOutput
    raw_text: str
    validated_output: RFQOutput | None
    pending_lines: list[int]  # line numbers the LLM still has to decide
    validation_messages: Annotated[list[AnyMessage], add_messages]


def initial_validation_state(rfq_output: RFQOutput, raw_text: str = "") -> ValidationState:
    """Input for ``graph.invoke``: an extraction result and the raw RFQ text it came from."""
    return {
        "rfq_output": rfq_output,
        "raw_text": raw_text,
        "validated_output": None,
        "pending_lines": [],
        "validation_messages": [],
    }


# --------------------------------------------------------------------------- LLM answer schema
class LineDecision(BaseModel):
    line: int = Field(description="Line number being decided.")
    status: Literal["matched", "ambiguous", "not_carried"] = Field(
        description="matched: exactly one catalog product fits every spec; ambiguous: several "
        "fit or the request depends on information not available; not_carried: Ridgeline "
        "sells nothing of that kind."
    )
    part_number: str | None = Field(
        default=None, description="Ridgeline part number (from a tool result) when matched."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in this decision.")
    reason: str = Field(description="One sentence: which specs matched, or what is missing.")


class LineDecisions(BaseModel):
    """Final answer: one decision per unresolved line."""

    decisions: list[LineDecision]


FINAL_TOOL = LineDecisions.__name__

SYSTEM_PROMPT = VALIDATION_SYSTEM_PROMPT


# --------------------------------------------------------------------------- line helpers
def _apply_match(line: RFQLine, part_number: str, method: MatchMethod, confidence: float,
                 note: str | None = None, clear_extraction_review: bool = False) -> RFQLine:
    """Point ``line`` at a catalog product: replacement chain, unit, confidence, notes.

    ``clear_extraction_review``: the LLM saw the extraction's flag/note and still matched,
    so its needs_human_review flag and note are replaced by the validation reason.
    """
    notes = [note] if note else []
    keep_review = not clear_extraction_review
    flags = [f for f in line.flags if f == "needs_human_review" and keep_review]
    base_note = line.note if keep_review else None
    chain = catalog.resolve_replacement(part_number)
    final = chain[-1]
    if len(chain) > 1:
        flags.append("discontinued_replaced")
        path = " -> ".join(p["part_number"] for p in chain)
        notes.append(f"{chain[0]['part_number']} is discontinued; substituted {path}.")
    if final["status"] == "discontinued":
        flags.append("needs_human_review")
        notes.append(f"{final['part_number']} is discontinued with no replacement.")

    if line.unit != final["unit"]:
        notes.append(f"Unit set to catalog unit {final['unit']} (extracted {line.unit}).")
        confidence -= CONFIDENCE["unit_changed_penalty"]

    update = {
        "expected_part_number": final["part_number"],
        "match_method": method,
        "unit": final["unit"],
        "flags": list(dict.fromkeys(flags)),
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "note": " ".join(filter(None, [base_note, *notes])) or None,
    }
    return _finish(line.model_copy(update=update))


def _mark(line: RFQLine, flag: str, note: str, confidence: float) -> RFQLine:
    update = {
        "expected_part_number": None,
        "match_method": None,
        "flags": list(dict.fromkeys([*line.flags, flag])),
        "confidence": confidence,
        "note": " ".join(filter(None, [line.note, note])),
    }
    return _finish(line.model_copy(update=update))


def _finish(line: RFQLine) -> RFQLine:
    """Recompute ``needs_review`` from validated facts: any flag, or confidence too low.

    Extraction's own ``needs_review`` is not carried over; its concerns survive as flags.
    """
    line = line.model_copy(
        update={"needs_review": bool(line.flags) or line.confidence < REVIEW_THRESHOLD}
    )
    return RFQLine.model_validate(line.model_dump())


def _match_deterministic(line: RFQLine) -> RFQLine | None:
    """Resolve by RL number or cross-reference. ``None`` means: leave it to the LLM."""
    rl_candidates = []
    if line.expected_part_number:
        rl_candidates.append(line.expected_part_number)
    rl_candidates += catalog.find_part_numbers(line.as_written)
    for pn in dict.fromkeys(rl_candidates):
        if catalog.get_product(pn):
            return _apply_match(line, pn, "ridgeline_part_number", CONFIDENCE["ridgeline_part_number"])

    for cpn in catalog.find_competitor_numbers(line.as_written):
        rows = catalog.cross_reference_rows(cpn)
        targets = list(dict.fromkeys(r["ridgeline_part_number"] for r in rows))
        if len(targets) > 1:
            return _mark(
                line, "needs_human_review",
                f"Cross-reference maps {cpn} to several parts ({', '.join(targets)}).", 0.4,
            )
        notes = [r["notes"] for r in rows if r["notes"]]
        if notes:
            return _apply_match(
                line, targets[0], "cross_reference", CONFIDENCE["cross_reference_with_note"],
                note=f"Cross-reference note for {cpn}: {'; '.join(notes)}.",
            )
        return _apply_match(line, targets[0], "cross_reference", CONFIDENCE["cross_reference"])
    return None


def _resolve_customer(output: RFQOutput, raw_text: str) -> dict:
    customer = None
    for value in (output.customer_id, output.customer_name):
        if value and (customer := catalog.find_customer(value)):
            break
    if customer is None and raw_text:
        customer = catalog.find_customer_in_text(raw_text)
    if customer is None:
        return {"customer_id": None}
    return {"customer_id": customer["customer_id"], "customer_name": customer["name"]}


def _describe(line: RFQLine, proposal: bool = False) -> str:
    text = f"line {line.line}: {line.as_written!r} qty={line.quantity} unit={line.unit}"
    if line.expected_part_number:
        product = catalog.get_product(line.expected_part_number)
        desc = product["description"] if product else "?"
        label = "PROPOSED" if proposal else "->"
        text += f" {label} {line.expected_part_number} via {line.match_method} ({desc})"
    if line.flags:
        text += f" flags={line.flags}"
    if line.note:
        text += f" note={line.note!r}"
    return text


def _task_message(output: RFQOutput, pending: list[int], raw_text: str) -> HumanMessage:
    resolved = [_describe(l) for l in output.lines if l.line not in pending]
    unresolved = [_describe(l, proposal=True) for l in output.lines if l.line in pending]
    return HumanMessage(
        "RAW RFQ TEXT:\n<<<\n" + (raw_text or "(not available)") + "\n>>>\n\n"
        "RESOLVED LINES (context only):\n" + ("\n".join(resolved) or "(none)") + "\n\n"
        "UNRESOLVED LINES (decide these):\n" + "\n".join(unresolved)
    )


def _confirm_proposal(line: RFQLine, original: RFQLine, d: LineDecision) -> RFQLine:
    """LLM verdict on an exact RL / cross-reference match that extraction had flagged."""
    if d.status == "matched" and d.part_number in (None, line.expected_part_number):
        # Concern settled: redo the deterministic match without the extraction flag/note.
        clean = original.model_copy(update={
            "flags": [f for f in original.flags if f != "needs_human_review"],
            "note": d.reason,
        })
        return _match_deterministic(clean) or line
    if d.status == "matched":
        reason = (f"Catalog match is {line.expected_part_number} but validation proposed "
                  f"{d.part_number}. {d.reason}")
    else:
        reason = d.reason
    return _finish(line.model_copy(update={
        "flags": list(dict.fromkeys([*line.flags, "needs_human_review"])),
        "confidence": min(line.confidence, 0.6),
        "note": " ".join(filter(None, [line.note, reason])),
    }))


def _apply_decisions(output: RFQOutput, pending: list[int], decisions: LineDecisions,
                     extracted: RFQOutput) -> RFQOutput:
    by_line = {d.line: d for d in decisions.decisions if d.line in pending}
    originals = {l.line: l for l in extracted.lines}
    lines = []
    for line in output.lines:
        if line.line not in pending:
            lines.append(line)
            continue
        d = by_line.get(line.line)
        if line.expected_part_number and d is not None:
            lines.append(_confirm_proposal(line, originals[line.line], d))
        elif d is None:
            lines.append(_mark(line, "needs_human_review", "Validation gave no decision.", 0.3))
        elif d.status == "matched" and d.part_number and catalog.get_product(d.part_number):
            conf = min(d.confidence, CONFIDENCE["description_cap"])
            lines.append(_apply_match(
                line, d.part_number, "description", conf, note=d.reason,
                clear_extraction_review=True,
            ))
        elif d.status == "not_carried":
            # The LLM ruled on the item; extraction's review flag is superseded.
            line = line.model_copy(
                update={"flags": [f for f in line.flags if f != "needs_human_review"]}
            )
            lines.append(_mark(line, "not_carried", d.reason, d.confidence))
        else:
            reason = d.reason if d.status == "ambiguous" else (
                f"Proposed part {d.part_number!r} is not in the catalog. {d.reason}"
            )
            lines.append(_mark(line, "needs_human_review", reason, min(d.confidence, 0.5)))
    return output.model_copy(update={"lines": lines})


# --------------------------------------------------------------------------- graph
def build_validation_graph(llm: BaseChatModel) -> CompiledStateGraph:
    """Compile the validation graph around a tool-calling chat model."""
    llm_with_tools = llm.bind_tools([*LLM_TOOLS, LineDecisions], tool_choice="any")
    structured_llm = llm.with_structured_output(LineDecisions)

    def catalog_match_node(state: ValidationState) -> dict:
        extracted = state["rfq_output"]
        raw_text = state.get("raw_text", "")
        lines, pending = [], []
        for line in extracted.lines:
            matched = _match_deterministic(line)
            if matched is None:
                pending.append(line.line)
                lines.append(line)
            else:
                # Extraction flagged it: the LLM confirms the exact match or keeps the flag.
                if "needs_human_review" in line.flags and matched.expected_part_number:
                    pending.append(line.line)
                lines.append(matched)
        output = extracted.model_copy(
            update={"lines": lines, **_resolve_customer(extracted, raw_text)}
        )
        update: dict = {"validated_output": output, "pending_lines": pending}
        if pending:
            update[MESSAGES_KEY] = [_task_message(output, pending, raw_text)]
        return update

    def validation_node(state: ValidationState) -> dict:
        output = state["validated_output"]
        pending = state["pending_lines"]
        prompt = [SystemMessage(SYSTEM_PROMPT), *state[MESSAGES_KEY]]

        turns = sum(isinstance(m, AIMessage) for m in state[MESSAGES_KEY])
        if turns >= MAX_LLM_TURNS:
            decisions = structured_llm.invoke(prompt)
            return {"validated_output": _apply_decisions(output, pending, decisions,
                                                         state["rfq_output"]),
                    "pending_lines": []}

        response: AIMessage = llm_with_tools.invoke(prompt)
        final_call = next((c for c in response.tool_calls if c["name"] == FINAL_TOOL), None)
        if final_call is None:
            return {MESSAGES_KEY: [response]}
        try:
            decisions = LineDecisions.model_validate(final_call["args"])
        except ValidationError:
            decisions = structured_llm.invoke(prompt)
        done = ToolMessage("Decisions recorded.", tool_call_id=final_call["id"])
        # Answer any other tool calls in the same message so the history stays valid.
        skipped = [
            ToolMessage("Not run: final answer given.", tool_call_id=c["id"])
            for c in response.tool_calls if c["id"] != final_call["id"]
        ]
        return {
            MESSAGES_KEY: [response, done, *skipped],
            "validated_output": _apply_decisions(output, pending, decisions, state["rfq_output"]),
            "pending_lines": [],
        }

    def route_after_catalog(state: ValidationState) -> str:
        return VALIDATION_NODE if state["pending_lines"] else END

    def route_after_validation(state: ValidationState) -> str:
        return VALIDATION_TOOL_NODE if state["pending_lines"] else END

    builder = StateGraph(ValidationState)
    builder.add_node(CATALOG_MATCH_NODE, catalog_match_node)
    builder.add_node(VALIDATION_NODE, validation_node)
    builder.add_node(
        VALIDATION_TOOL_NODE,
        ToolNode(LLM_TOOLS, messages_key=MESSAGES_KEY, handle_tool_errors=True),
    )
    builder.add_edge(START, CATALOG_MATCH_NODE)
    builder.add_conditional_edges(
        CATALOG_MATCH_NODE, route_after_catalog, {VALIDATION_NODE: VALIDATION_NODE, END: END}
    )
    builder.add_conditional_edges(
        VALIDATION_NODE, route_after_validation,
        {VALIDATION_TOOL_NODE: VALIDATION_TOOL_NODE, END: END},
    )
    builder.add_edge(VALIDATION_TOOL_NODE, VALIDATION_NODE)
    return builder.compile()
