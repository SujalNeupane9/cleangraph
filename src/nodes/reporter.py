# src/nodes/reporter.py
from pathlib import Path
from src.graph.state import CleanGraphState


def reporter_node(state: CleanGraphState) -> dict:
    profile = state["profile"] or {}
    cleaning_log = state["cleaning_log"] or []
    analysis = state["analysis"] or "(no analysis produced)"

    raw_shape = profile.get("shape", [None, None])
    raw_rows = raw_shape[0]
    columns = raw_shape[1]
    cleaned_df = state.get("cleaned_df")
    cleaned_rows = len(cleaned_df) if cleaned_df is not None else None

    lines = []
    lines.append("# CleanGraph Report")
    lines.append("")
    lines.append(f"**Source:** `{state['file_path']}`")
    lines.append(f"**Cleaned output:** `{state.get('cleaned_path', 'n/a')}`")
    lines.append("")

    lines.append("## Dataset Overview")
    lines.append(f"- Original rows: {raw_rows}")
    lines.append(f"- Cleaned rows: {cleaned_rows}")
    lines.append(f"- Columns: {columns}")
    lines.append("")

    lines.append("## Cleaning Log")
    for entry in cleaning_log:
        lines.append(f"- {entry}")
    lines.append("")

    lines.append("## Key Insights")
    lines.append(analysis)
    lines.append("")

    report = "\n".join(lines)

    # Save report next to the cleaned CSV
    if state.get("cleaned_path"):
        report_path = Path(state["cleaned_path"]).with_suffix(".md")
        report_path.write_text(report, encoding="utf-8")

    return {"report": report}