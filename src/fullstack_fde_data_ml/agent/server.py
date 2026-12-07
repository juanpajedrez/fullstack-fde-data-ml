"""Graphs served by ``langgraph dev`` (see ``langgraph.json``).

The LangGraph server adds its own checkpointer, so these are compiled without one. The chat
model comes from ``.env`` (``LLM_MODEL``) through ``llm.get_chat_model``.
"""

from fullstack_fde_data_ml.agent.graph import build_agent_graph
from fullstack_fde_data_ml.extraction import build_extraction_graph
from fullstack_fde_data_ml.llm import get_chat_model

_llm = get_chat_model()

# Full pipeline: intake -> extraction -> validation -> output
rfq_agent = build_agent_graph(_llm)

# Extraction step only (extraction_node <-> extraction_tool_node)
rfq_extraction = build_extraction_graph(_llm)
