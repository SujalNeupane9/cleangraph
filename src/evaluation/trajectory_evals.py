# src/evaluation/trajectory_evals.py
import json
from agentevals.graph_trajectory.utils import (
    extract_langgraph_trajectory_from_thread,
)
from agentevals.graph_trajectory.llm import create_graph_trajectory_llm_as_judge
from agentevals.graph_trajectory.strict import graph_trajectory_strict_match


def _sanitize(obj):
    """Recursively convert non-JSON-serializable objects to strings."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(type(obj).__name__)


def evaluate_trajectory(graph, thread_id: str):
    """Run both LLM-as-judge and deterministic strict match on a thread."""
    extracted = extract_langgraph_trajectory_from_thread(
        graph, {"configurable": {"thread_id": thread_id}}
    )

    # 1. Deterministic strict match against expected node sequence
    reference = {
        "results": [],
        "steps": [["__start__", "loader", "cleaner", "analyzer", "reporter", "quality_check"]],
    }
    match_result = graph_trajectory_strict_match(
        outputs=extracted["outputs"],
        reference_outputs=reference,
    )

    # 2. LLM-as-judge (flexible, handles retries)
    evaluator = create_graph_trajectory_llm_as_judge(
        model="google_genai:gemini-3.1-flash-lite",
    )
    llm_result = evaluator(
        inputs=_sanitize(extracted["inputs"]),
        outputs=_sanitize(extracted["outputs"]),
    )

    return {"strict_match": match_result, "llm_judge": llm_result}