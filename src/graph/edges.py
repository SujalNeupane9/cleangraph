from langgraph.graph import END
from src.graph.state import CleanGraphState

QUALITY_THRESHOLD = 7.0
MAX_RETRIES = 1


def route_after_quality(state: CleanGraphState) -> str:
    """Decide whether to retry analysis or end the graph."""
    score = state.get("quality_score") or 0.0
    retries = state.get("retry_count") or 0

    if score >= QUALITY_THRESHOLD or retries >= MAX_RETRIES:
        return END
    return "analyzer"