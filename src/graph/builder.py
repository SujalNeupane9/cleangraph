# src/graph/builder.py
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from src.graph.state import CleanGraphState
from src.graph.edges import route_after_quality
from src.nodes.loader import loader_node
from src.nodes.cleaner import cleaner_node
from src.nodes.analyzer import analyzer_node
from src.nodes.reporter import reporter_node
from src.nodes.quality_check import quality_check_node

builder = StateGraph(CleanGraphState)
builder.add_node("loader", loader_node)
builder.add_node("cleaner", cleaner_node)
builder.add_node("analyzer", analyzer_node)
builder.add_node("reporter", reporter_node)
builder.add_node("quality_check", quality_check_node)

builder.add_edge(START, "loader")
builder.add_edge("loader", "cleaner")
builder.add_edge("cleaner", "analyzer")
builder.add_edge("analyzer", "reporter")
builder.add_edge("reporter", "quality_check")
builder.add_conditional_edges(
    "quality_check",
    route_after_quality,
    {"analyzer": "analyzer", END: END},
)

graph = builder.compile(
    checkpointer=InMemorySaver(
        serde=JsonPlusSerializer(pickle_fallback=True)
    )
)

# Save the Mermaid graph diagram to flow/
_flow_dir = Path(__file__).resolve().parents[2] / "flow"
_flow_dir.mkdir(exist_ok=True)
_graph_png = graph.get_graph().draw_mermaid_png()
(_flow_dir / "cleangraph.png").write_bytes(_graph_png)