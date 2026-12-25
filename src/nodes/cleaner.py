from pathlib import Path
from src.graph.state import CleanGraphState
from src.services import cleaning_service as cs
from src.services.llm_service import get_cleaning_plan


def cleaner_node(state: CleanGraphState) -> dict:
    df = state["raw_df"].copy()
    log = []

    df, msg = cs.drop_duplicates(df)
    log.append(msg)

    sample_rows = df.head(5).to_dict(orient="records")
    plan = plan = get_cleaning_plan(state["profile"], sample_rows, df=df)
    df, plan_log = cs.apply_plan(df, plan)
    log.extend(plan_log)

    src = Path(state["file_path"])
    out = src.with_name(src.stem + "_cleaned.csv")
    df.to_csv(out, index=False)
    log.append(f"Saved cleaned data to {out}")

    return {
        "cleaned_df": df,
        "cleaning_log": log,
        "cleaning_plan": plan,
        "cleaned_path": str(out),
    }