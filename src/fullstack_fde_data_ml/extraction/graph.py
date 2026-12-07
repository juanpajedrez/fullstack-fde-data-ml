"""LangGraph extraction step: read an RFQ file with tools and extract an ``RFQOutput``.

    START -> extraction_node <-> extraction_tool_node
                   |
                   +--> END   (once the LLM has called RFQOutput)

- ``extraction_node`` (LLM + ``EXTRACTION_TOOLS`` + ``RFQOutput``, ``tool_choice="any"``):
  every turn is a tool call. A reader call is routed to ``extraction_tool_node``; a call to
  ``RFQOutput`` is the LLM deciding what to extract, which ends the graph.
- ``extraction_tool_node``: runs the reader and returns the raw text to ``extraction_node``.

The result is ``state["rfq_output"]`` plus ``state["raw_text"]`` (everything the readers
returned): the input ``initial_validation_state`` expects.
"""

from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from fullstack_fde_data_ml.extraction.tools import EXTRACTION_TOOLS
from fullstack_fde_data_ml.prompts import EXTRACTION_SYSTEM_PROMPT
from fullstack_fde_data_ml.schemas import RFQOutput

EXTRACTION_NODE = "extraction_node"
EXTRACTION_TOOL_NODE = "extraction_tool_node"
FINAL_TOOL = RFQOutput.__name__

# Tool-calling turns the LLM gets before it must answer.
MAX_LLM_TURNS = 6


# --------------------------------------------------------------------------- state
class ExtractionState(MessagesState):
    """Input: ``file_name`` (+ the first message). Output: ``rfq_output`` and ``raw_text``."""

    file_name: str
    raw_text: str
    rfq_output: RFQOutput | None


def initial_state(file_name: str) -> ExtractionState:
    """Input for ``graph.invoke``: a file name inside ``data/rfqs``."""
    return {
        "file_name": file_name,
        "raw_text": "",
        "rfq_output": None,
        "messages": [HumanMessage(f"Extract the RFQ in file: {file_name}")],
    }


def _raw_text(messages: list[AnyMessage]) -> str:
    """Everything the reader tools returned, in call order."""
    return "\n\n".join(
        str(m.content) for m in messages if isinstance(m, ToolMessage) and m.status != "error"
    )


# --------------------------------------------------------------------------- graph
def build_extraction_graph(llm: BaseChatModel) -> CompiledStateGraph:
    """Compile the extraction graph around a tool-calling chat model."""
    llm_with_tools = llm.bind_tools([*EXTRACTION_TOOLS, RFQOutput], tool_choice="any")
    structured_llm = llm.with_structured_output(RFQOutput)

    def _finish(state: ExtractionState, output: RFQOutput, messages: list[AnyMessage]) -> dict:
        output.rfq_id = Path(state["file_name"]).stem
        return {
            "messages": messages,
            "rfq_output": output,
            "raw_text": _raw_text(state["messages"]),
        }

    def extraction_node(state: ExtractionState) -> dict:
        prompt = [SystemMessage(EXTRACTION_SYSTEM_PROMPT), *state["messages"]]

        turns = sum(isinstance(m, AIMessage) for m in state["messages"])
        if turns >= MAX_LLM_TURNS:
            return _finish(state, structured_llm.invoke(prompt), [])

        response: AIMessage = llm_with_tools.invoke(prompt)
        final_call = next((c for c in response.tool_calls if c["name"] == FINAL_TOOL), None)
        if final_call is None:
            return {"messages": [response]}  # a reader call -> extraction_tool_node

        # The LLM decided what to extract.
        try:
            output = RFQOutput.model_validate(final_call["args"])
        except ValidationError:
            output = structured_llm.invoke(prompt)  # retry in strict structured mode
        done = ToolMessage("Extraction recorded.", tool_call_id=final_call["id"])
        # Answer any other tool calls in the same message so the history stays valid.
        skipped = [
            ToolMessage("Not run: final answer given.", tool_call_id=c["id"])
            for c in response.tool_calls
            if c["id"] != final_call["id"]
        ]
        return _finish(state, output, [response, done, *skipped])

    def route_after_extraction(state: ExtractionState) -> str:
        return END if state.get("rfq_output") is not None else EXTRACTION_TOOL_NODE

    builder = StateGraph(ExtractionState)
    builder.add_node(EXTRACTION_NODE, extraction_node)
    builder.add_node(EXTRACTION_TOOL_NODE, ToolNode(EXTRACTION_TOOLS, handle_tool_errors=True))
    builder.add_edge(START, EXTRACTION_NODE)
    builder.add_conditional_edges(
        EXTRACTION_NODE,
        route_after_extraction,
        {EXTRACTION_TOOL_NODE: EXTRACTION_TOOL_NODE, END: END},
    )
    builder.add_edge(EXTRACTION_TOOL_NODE, EXTRACTION_NODE)
    return builder.compile()
