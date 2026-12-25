# app.py
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="CleanGraph", page_icon="🧹", layout="wide")
st.title("CleanGraph")
st.caption("Upload a CSV to clean it, analyze it and check the quality of the run.")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


@st.cache_resource
def load_graph():
    from src.graph.builder import graph
    return graph


graph = load_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


def _render_chart(spec: dict, df: pd.DataFrame):
    """Render a single chart spec using Streamlit. Raises on invalid spec."""
    col = spec.get("column")
    if col not in df.columns:
        st.warning(f"Chart skipped — column '{col}' not found in cleaned data.")
        return

    chart_type = spec.get("type", "bar")
    title = spec.get("title", "")
    if title:
        st.markdown(f"**{title}**")

    if chart_type == "histogram":
        bins = spec.get("bins", 30)
        binned = pd.cut(df[col].dropna(), bins=bins)
        counts = binned.value_counts().sort_index()
        counts.index = counts.index.astype(str)
        st.bar_chart(counts)

    elif chart_type == "bar":
        value_col = spec.get("value_column")
        agg = spec.get("aggregation", "count")
        if value_col and value_col in df.columns:
            if agg in ("mean", "sum", "median", "count"):
                grouped = df.groupby(col)[value_col].agg(agg).sort_values(ascending=False)
                st.bar_chart(grouped)
            else:
                st.warning(f"Unknown aggregation '{agg}' — defaulting to count.")
                st.bar_chart(df[col].value_counts())
        else:
            st.bar_chart(df[col].value_counts())

    elif chart_type == "line":
        st.line_chart(df[col].dropna())

    elif chart_type == "box":
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.boxplot(df[col].dropna())
        ax.set_ylabel(col)
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning(f"Unknown chart type: '{chart_type}'")


def show_results(result, eval_result):
    profile = result.get("profile") or {}
    shape = profile.get("shape", ["?", "?"])
    original_rows = shape[0]
    cleaned_rows = len(result.get("cleaned_df", []))

    # Headline numbers
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original rows", original_rows, border=True)
    col2.metric(
        "Cleaned rows",
        cleaned_rows,
        delta=cleaned_rows - original_rows if isinstance(original_rows, int) else None,
        delta_color="off",
        border=True,
    )
    col3.metric("Columns", shape[1], border=True)
    col4.metric("Quality score", result.get("quality_score", "N/A"), border=True)

    if result.get("quality_reason"):
        st.info(result["quality_reason"], icon="💬")

    insights, data, charts, log, evaluation, raw = st.tabs(
        [
            "Key insights",
            "Cleaned data",
            "Charts",
            "Cleaning log",
            "Trajectory evaluation",
            "Raw result",
        ]
    )

    with insights:
        with st.container(border=True):
            st.markdown(result.get("analysis") or "No analysis was returned.")

    with data:
        if result.get("cleaned_df") is not None:
            st.dataframe(result["cleaned_df"], hide_index=True)
        if result.get("cleaned_path"):
            cleaned_path = Path(result["cleaned_path"])
            st.download_button(
                "Download cleaned CSV",
                data=cleaned_path.read_bytes(),
                file_name=cleaned_path.name,
                mime="text/csv",
                type="primary",
                icon="⬇️",
            )

    with charts:
        chart_specs = result.get("charts") or []
        if not chart_specs:
            st.info("No charts were proposed for this dataset.")
        else:
            df = result.get("cleaned_df")
            if df is None:
                st.warning("No cleaned DataFrame available to render charts.")
            else:
                for spec in chart_specs:
                    try:
                        with st.container(border=True):
                            _render_chart(spec, df)
                    except Exception as e:
                        st.warning(f"Could not render chart '{spec.get('title', '')}': {e}")

    with log:
        entries = result.get("cleaning_log", [])
        if entries:
            with st.container(border=True):
                st.markdown("\n".join(f"{i}. {entry}" for i, entry in enumerate(entries, 1)))
        else:
            st.write("No cleaning steps were logged.")

    with evaluation:
        if eval_result is None:
            st.warning("The trajectory evaluation didn’t finish. Run CleanGraph again to retry.")
        else:
            col1, col2 = st.columns(2)
            col1.metric("Strict match", eval_result["strict_match"]["score"], border=True)
            col2.metric("LLM judge", eval_result["llm_judge"]["score"], border=True)
            comment = eval_result["llm_judge"].get("comment")
            if comment:
                with st.container(border=True):
                    st.markdown("**Judge comment**")
                    st.write(comment)

    with raw:
        st.caption("Full result dict returned by `graph.invoke()`. DataFrames are shown as previews; use the sections below to inspect them.")
        raw_result = dict(result)
        # Replace DataFrames with a short repr so the JSON viewer stays compact
        for key in ("raw_df", "cleaned_df"):
            if key in raw_result and raw_result[key] is not None:
                df = raw_result[key]
                raw_result[key] = f"<DataFrame shape={df.shape} dtypes={dict(df.dtypes.astype(str))}>"
        st.json(raw_result)
        st.caption("Full trajectory evaluation result:")
        st.json(eval_result)


uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    csv_path = DATA_DIR / uploaded.name
    csv_path.write_bytes(uploaded.getvalue())
    st.caption(f"Saved to `{csv_path}`")

    if st.button("Run CleanGraph", type="primary"):
        # Fresh thread per run — prevents checkpointer state leaking across uploads
        st.session_state.thread_id = str(uuid.uuid4())

        with st.spinner("Running pipeline..."):
            result = graph.invoke(
                {"file_path": str(csv_path)},
                config={
                    "configurable": {"thread_id": st.session_state.thread_id},
                    "tags": ["streamlit", "csv-analysis"],
                    "metadata": {
                        "csv_filename": uploaded.name,
                        "session_id": st.session_state.thread_id,
                    },
                },
            )

        # Keep results so they survive reruns, such as clicking download
        st.session_state.run = {"file_id": uploaded.file_id, "result": result, "eval": None}

        with st.spinner("Running trajectory eval..."):
            from src.evaluation.trajectory_evals import evaluate_trajectory
            eval_result = evaluate_trajectory(graph, st.session_state.thread_id)

        st.session_state.run["eval"] = eval_result

    run = st.session_state.get("run")
    if run and run["file_id"] == uploaded.file_id:
        st.divider()
        show_results(run["result"], run["eval"])