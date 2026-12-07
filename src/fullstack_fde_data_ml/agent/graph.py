"""The full RFQ agent: extraction -> validation -> output, as one LangGraph graph.

    START -> intake_node -> extraction -> (any lines?) -> validation -> output_node -> END
                                             |                          ^
                                             +--------------------------+   (nothing read: stub)

- ``intake_node`` (no LLM): starts a clean run. Takes ``file_name`` from the input, or finds
  an RFQ file name in the last user message (so a chat message alone is enough, e.g. in
  LangGraph Studio), and clears the results of any earlier run on the same thread.
- ``extraction``: the extraction graph (``extraction_node`` <-> ``extraction_tool_node``)
  as a subgraph. Reads the file, fills ``rfq_output`` and ``raw_text``.
- ``validation``: the validation graph (``catalog_match_node`` -> ``validation_node`` <->
  ``validation_tool_node``) as a subgraph. Reads ``rfq_output`` + ``raw_text``, fills
  ``validated_output``.
- ``output_node`` (no LLM): builds the submission JSON in ``final_output``; a stub when
  extraction found no lines (e.g. the photo with OCR disabled).

The subgraphs share state keys with this graph, so each one reads what the previous step
wrote. Writing ``final_output`` to disk is left to the caller (``write_submission``).
"""

import re
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.graph.state import CompiledStateGraph

from fullstack_fde_data_ml.agent.output import stub_reason, stub_submission, to_submission
from fullstack_fde_data_ml.config import RFQ_DIR
from fullstack_fde_data_ml.extraction import ExtractionState, build_extraction_graph
from fullstack_fde_data_ml.extraction import initial_state as initial_extraction_state
from fullstack_fde_data_ml.schemas import RFQOutput
from fullstack_fde_data_ml.validation import build_validation_graph

INTAKE_NODE = "intake_node"
EXTRACTION = "extraction"
VALIDATION = "validation"
OUTPUT_NODE = "output_node"


# --------------------------------------------------------------------------- state
class AgentState(ExtractionState):
    """Extraction keys (messages, file_name, raw_text, rfq_output) + validation keys + result."""

    validated_output: RFQOutput | None
    pending_lines: list[int]
    validation_messages: Annotated[list[AnyMessage], add_messages]
    final_output: dict | None


def initial_agent_state(file_name: str) -> AgentState:
    """Input for ``agent.invoke``: a file name inside ``data/rfqs``."""
    return {
        **initial_extraction_state(file_name),
        "validated_output": None,
        "pending_lines": [],
        "validation_messages": [],
        "final_output": None,
    }


def find_rfq_file(text: str) -> str | None:
    """The RFQ file named in ``text``: full name ("rfq_01_email.txt") or stem ("rfq_01_email")."""
    names = sorted((p.name for p in RFQ_DIR.iterdir() if p.is_file()), key=len, reverse=True)
    lowered = text.lower()
    for name in names:
        stem = name.rsplit(".", 1)[0].lower()
        if re.search(rf"(?<![\w.-]){re.escape(stem)}(?:\.\w+)?(?![\w-])", lowered):
            return name
    return None


def summarize(final: dict) -> str:
    """Short, readable answer for chat UIs (the full JSON is in ``final_output``)."""
    header = (
        f"**{final['rfq_id']}**: customer {final['customer_name'] or 'unknown'} "
        f"({final['customer_id'] or 'no id'}), {len(final['lines'])} line(s)"
    )
    rows = []
    for line in final["lines"]:
        part = line["ridgeline_part_number"] or "-"
        how = f" via {line['match_method']}" if line["match_method"] else ""
        review = "  REVIEW: " + (line["note"] or ", ".join(line["flags"])) if line["needs_review"] else ""
        qty = f"{line['quantity']} {line['unit']}" if line["quantity"] is not None else "-"
        rows.append(f"{line['line']}. {line['as_written']} | {qty} | {part}{how}{review}")
    return "\n".join([header, *rows])


def intake_node(state: AgentState) -> dict:
    """Resolve the file to process and reset everything a previous run left in the state."""
    # A file named in the latest user message wins; otherwise use the `file_name` input.
    # Messages written by this node (name=INTAKE_NODE) are not user input.
    messages = state.get("messages", [])
    last_user = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage) and m.name != INTAKE_NODE),
        None,
    )
    named = find_rfq_file(str(last_user.content)) if last_user else None
    file_name = named or state.get("file_name")
    if not file_name:
        available = ", ".join(sorted(p.name for p in RFQ_DIR.iterdir() if p.is_file()))
        raise ValueError(f"Name an RFQ file to process, one of: {available}")
    if not (RFQ_DIR / file_name).is_file():
        raise ValueError(f"No file named {file_name!r} in {RFQ_DIR}")

    request = HumanMessage(f"Extract the RFQ in file: {file_name}", name=INTAKE_NODE)
    return {
        "file_name": file_name,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), request],
        "validation_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "raw_text": "",
        "rfq_output": None,
        "validated_output": None,
        "pending_lines": [],
        "final_output": None,
    }


# --------------------------------------------------------------------------- graph
def build_agent_graph(llm: BaseChatModel) -> CompiledStateGraph:
    """Compile the full agent; both subgraphs use the same chat model."""

    def route_after_extraction(state: AgentState) -> str:
        output = state.get("rfq_output")
        return VALIDATION if output is not None and output.lines else OUTPUT_NODE

    def output_node(state: AgentState) -> dict:
        extracted = state["rfq_output"]
        validated = state.get("validated_output")
        if validated is not None and validated.lines:
            final = to_submission(validated)
        else:
            reason = stub_reason(state["file_name"], state.get("raw_text", ""))
            final = stub_submission(extracted, state["file_name"], reason)
        return {"final_output": final, "messages": [AIMessage(summarize(final))]}

    builder = StateGraph(AgentState)
    builder.add_node(INTAKE_NODE, intake_node)
    builder.add_node(EXTRACTION, build_extraction_graph(llm))
    builder.add_node(VALIDATION, build_validation_graph(llm))
    builder.add_node(OUTPUT_NODE, output_node)
    builder.add_edge(START, INTAKE_NODE)
    builder.add_edge(INTAKE_NODE, EXTRACTION)
    builder.add_conditional_edges(
        EXTRACTION, route_after_extraction, {VALIDATION: VALIDATION, OUTPUT_NODE: OUTPUT_NODE}
    )
    builder.add_edge(VALIDATION, OUTPUT_NODE)
    builder.add_edge(OUTPUT_NODE, END)
    return builder.compile()
