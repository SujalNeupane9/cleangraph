# src/nodes/quality_check.py
import json
from src.graph.state import CleanGraphState
from src.services.llm_service import _get_llm, _extract_text


def quality_check_node(state: CleanGraphState) -> dict:
    """Score the report with an LLM judge (1-10).

    Returns quality_score and quality_reason. Does NOT touch retry_count —
    the edge function increments it when a retry is actually triggered.
    """
    llm = _get_llm()

    report = state.get("report") or ""
    analysis = state.get("analysis") or ""

    prompt = f"""You are a strict quality judge for a data analysis report.

Score the following report from 1 to 10 based on:
- Accuracy: are the numbers and claims consistent with the data?
- Completeness: does it cover dataset overview, cleaning actions, and insights?
- Specificity: does it cite concrete column names and values?

Report:
{report}

Analysis text:
{analysis}

Return ONLY valid JSON:
{{"score": <integer 1-10>, "reason": "<one sentence>"}}
"""

    response = llm.invoke(prompt)
    text = _extract_text(response)

    try:
        parsed = json.loads(text)
        score = float(parsed.get("score", 0))
        reason = parsed.get("reason", "")
    except (json.JSONDecodeError, ValueError, TypeError):
        score = 0.0
        reason = f"could not parse judge output: {text[:200]}"

    return {
        "quality_score": score,
        "quality_reason": reason,
    }