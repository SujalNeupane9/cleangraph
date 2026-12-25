import json
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()


def _get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.4)


def _extract_text(response) -> str:
    """Normalize Gemini's response.content to a plain string.
    In langchain-google-genai v4.x, content may be a list of content blocks."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _categorical_summary(df, max_unique: int = 25) -> dict:
    """Return {column: {value: count}} for low-cardinality object columns."""
    summary = {}
    for col in df.columns:
        if df[col].dtype == "object":
            n_unique = df[col].dropna().nunique()
            if n_unique <= max_unique:
                counts = df[col].value_counts(dropna=False).to_dict()
                summary[col] = {str(k): int(v) for k, v in counts.items()}
    return summary


def get_cleaning_plan(profile: dict, sample_rows: list[dict], df=None) -> dict:
    """Ask Gemini to propose per-column cleaning rules based on the profile."""
    llm = _get_llm()

    cat_summary = _categorical_summary(df) if df is not None else {}

    prompt = f"""You are a data cleaning expert.

Dataset profile:
{json.dumps(profile, indent=2, default=str)}

Sample rows (first 5):
{json.dumps(sample_rows, indent=2, default=str)}

Categorical value counts (for low-cardinality columns):
{json.dumps(cat_summary, indent=2, default=str)}

For each column in the profile, propose cleaning rules based on what the column
name, dtype, and sample values suggest it should contain.

CRITICAL RULES for valid_values:
- valid_values must be a SUPERSET of values already present in the column.
- Do NOT list only a few values and discard the rest — that destroys data.
- Only use valid_values to specify the canonical/normalized set (e.g. merge
  "Yes"/"yes"/"Y" into "Yes"), and include every legitimate distinct value.
- If you are unsure what the full set of legitimate values is, OMIT valid_values
  and use only null_fill for missing values.

Return ONLY valid JSON:
{{
  "rules": [
    {{
      "column": "<exact column name from profile>",
      "valid_range": [low, high],
      "valid_values": ["a", "b"],
      "null_fill": "median|mean|mode|none",
      "reason": "why this rule"
    }}
  ]
}}
Omit valid_range for non-numeric columns and valid_values when the column is not categorical.
"""

    response = llm.invoke(prompt)
    return json.loads(_extract_text(response))


def get_analysis(profile: dict, cleaned_summary: dict, cleaning_log: list[str]) -> str:
    """Ask Gemini to produce key insights from the cleaned dataset."""
    llm = _get_llm()

    prompt = f"""You are a data analyst. Given this cleaned dataset, produce 3-5 concise,
specific insights. Each insight should reference actual numbers from the data.

Original profile:
{json.dumps(profile, indent=2, default=str)}

Cleaned data summary (describe() + value counts for categoricals):
{json.dumps(cleaned_summary, indent=2, default=str)}

Cleaning actions taken:
{json.dumps(cleaning_log, indent=2, default=str)}

Return plain text (not JSON), numbered 1-5. Be specific — cite column names and values.
Do not speculate beyond what the data supports.
"""
    response = llm.invoke(prompt)
    return _extract_text(response)