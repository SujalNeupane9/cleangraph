# src/services/llm_service.py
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

CRITICAL RULES for numeric columns:
- For numeric columns that look like salaries, ages, counts, or ratings
  (even if dtype is object because of currency symbols like "$" or "AED"),
  propose a valid_range with reasonable bounds.
- Example: Salary might have valid_range [0, 500000]; Age [0, 120];
  Project Count [0, 100]. Bounds must be wide enough to keep legitimate
  values but exclude obvious outliers like negative numbers or 999,999,999.
- If a column is numeric but you cannot determine reasonable bounds,
  omit valid_range and rely on null_fill.

CRITICAL RULES for categorical columns:
- Use "value_map" to normalize dirty variants to a canonical form, e.g.
  {{"male": "Male", "M": "Male", "F": "Female", "UNKNOWN": null}}
  The value null means "treat this value as missing (will be filled via null_fill)".
- Use "valid_values" ONLY for the canonical set of legitimate values AFTER
  applying value_map, e.g. ["Male", "Female", "Other"].
- valid_values must be a SUPERSET of all values that remain after value_map.
- Do NOT list only a few values and discard the rest — that destroys data.
- If you are unsure what the full set of legitimate values is, OMIT valid_values
  and use only value_map + null_fill.
- Only include entries in value_map for variants that actually appear in the
  categorical value counts above.

Return ONLY valid JSON:
{{
  "rules": [
    {{
      "column": "<exact column name from profile>",
      "valid_range": [low, high],
      "value_map": {{"dirty": "canonical", "bad": null}},
      "valid_values": ["a", "b"],
      "null_fill": "median|mean|mode|none",
      "reason": "why this rule"
    }}
  ]
}}
Omit valid_range for non-numeric columns, value_map when the column has no
variants to normalize, and valid_values when the column is not categorical.
"""

    response = llm.invoke(prompt)
    return json.loads(_extract_text(response))


def get_analysis(profile: dict, cleaned_summary: dict, cleaning_log: list[str]) -> dict:
    """Ask Gemini to produce key insights AND chart specifications."""
    llm = _get_llm()

    prompt = f"""You are a data analyst. Given this cleaned dataset, produce:
1. 3-5 concise insights (plain text, numbered 1-5, citing column names and values)
2. 2-4 chart specifications that visualize the most important patterns

Original profile:
{json.dumps(profile, indent=2, default=str)}

Cleaned data summary (describe() + value counts for categoricals):
{json.dumps(cleaned_summary, indent=2, default=str)}

Cleaning actions taken:
{json.dumps(cleaning_log, indent=2, default=str)}

Return ONLY valid JSON:
{{
  "insights": "1. ...\\n2. ...",
  "charts": [
    {{
      "title": "short chart title",
      "type": "histogram|bar|line|box",
      "column": "exact column name from the cleaned data",
      "value_column": "optional — for bar charts with aggregation",
      "aggregation": "count|mean|sum|median",
      "bins": 30
    }}
  ]
}}

Rules for charts:
- column must be an exact column name from the cleaned data
- Use histogram for numeric distributions, bar for categorical counts or
  category-vs-numeric comparisons, line for time series, box for numeric spread
- Keep titles short and specific
- Do not propose charts for columns that are mostly null or constant
"""
    response = llm.invoke(prompt)
    return json.loads(_extract_text(response))