# src/graph/state.py
from typing import TypedDict, Optional, Any


class CleanGraphState(TypedDict):
    file_path: str
    raw_df: Optional[Any]
    profile: Optional[dict]
    cleaned_df: Optional[Any]
    cleaning_log: Optional[list[str]]
    cleaning_plan: Optional[dict]
    cleaned_path: Optional[str]
    analysis: Optional[str]
    charts: Optional[list[dict]]
    report: Optional[str]
    quality_score: Optional[float]
    quality_reason: Optional[str]
    retry_count: Optional[int]