# src/nodes/analyzer.py
from src.graph.state import CleanGraphState
from src.services.llm_service import get_analysis, _categorical_summary


def _numeric_summary(df, max_cols: int = 20) -> dict:
    """describe() for numeric columns, capped to keep the prompt small."""
    num = df.select_dtypes(include="number")
    if num.empty:
        return {}
    desc = num.describe().to_dict()
    return {col: {k: float(v) if v == v else None for k, v in stats.items()}
            for col, stats in list(desc.items())[:max_cols]}


def analyzer_node(state: CleanGraphState) -> dict:
    df = state["cleaned_df"]

    cleaned_summary = {
        "shape": list(df.shape),
        "numeric": _numeric_summary(df),
        "categorical": _categorical_summary(df),
    }

    result = get_analysis(
        profile=state["profile"],
        cleaned_summary=cleaned_summary,
        cleaning_log=state["cleaning_log"] or [],
    )

    update = {
        "analysis": result.get("insights", ""),
        "charts": result.get("charts", []),
    }

    # If quality_score is already set, we're on a retry pass — increment retry_count.
    if state.get("quality_score") is not None:
        update["retry_count"] = (state.get("retry_count") or 0) + 1

    return update