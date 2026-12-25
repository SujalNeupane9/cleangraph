import pandas as pd
from pathlib import Path
from src.graph.state import CleanGraphState

def loader_node(state: CleanGraphState) -> dict:
    path = Path(state["file_path"])

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.suffix}")

    df = pd.read_csv(path)
    profile = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
    }
    return {"raw_df": df, "profile": profile}