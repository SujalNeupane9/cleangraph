# CleanGraph

A LangGraph-based CSV data analysis agent that loads, cleans, analyzes, and reports on messy datasets — with traceability and trajectory evaluation built in.

## What It Does

CleanGraph takes a CSV file and runs it through a multi-step pipeline:

```
loader → cleaner → analyzer → reporter → quality_check
                        ↑                     │
                        └──── retry ──────────┘
```

| Node | Responsibility |
|---|---|
| **loader** | Reads the CSV, produces a profile (shape, dtypes, missing counts) |
| **cleaner** | LLM proposes per-column cleaning rules; pandas executes them deterministically; saves `{stem}_cleaned.csv` |
| **analyzer** | Gemini reads the cleaned summary + cleaning log and produces key insights |
| **reporter** | Assembles a markdown report (overview, cleaning log, insights) and saves it |
| **quality_check** | LLM judge scores the report 1–10; if below threshold, retries the analyzer once |

## Features

- **LLM-guided cleaning** — Gemini inspects the profile and sample rows, proposes semantic rules (valid ranges, value maps, valid categories, null fill strategies), and pandas executes them. The LLM decides *what* to clean; pandas does the *how*.
- **Deterministic execution** — cleaning rules are applied by pandas, not the LLM, so results are reproducible and testable.
- **Variant normalization** — `value_map` merges dirty categorical variants (`"male"`, `"M"`, `"MALE"`) into a canonical form (`"Male"`) before validity checks, so variants are normalized rather than nulled.
- **Safety guards** — rules that would null out more than 50% of a column are skipped; parse failures on judge output fall back to score 0 (triggering a retry) rather than crashing.
- **Quality loop** — the report is scored by an LLM judge; scores below 7 trigger exactly one retry (controlled by `MAX_RETRIES = 1` in `edges.py`).
- **Traceability** — every node, LLM call, and tool call is traced via LangSmith, with `tags`, `metadata`, and `thread_id` for filtering.
- **Agent Evals** — trajectory evaluation with both deterministic strict match and flexible LLM-as-judge.
- **Streamlit frontend** — upload a CSV, run the pipeline, view insights, cleaned data, cleaning log, evaluation scores, and the raw result dict.

## Project Structure

```
cleangraph/
├── app.py                          # Streamlit frontend
├── langgraph.json                  # LangGraph config
├── requirements.txt
├── .env                            # API keys (gitignored)
├── .env.example
├── .gitignore
├── data/                           # Uploaded + cleaned CSVs
├── flow/                           # Generated graph diagram (cleangraph.png)
├── trace/
│   └── sample-trace.json           # Sanitized LangSmith LLM-run export
└── src/
    ├── main.py                     # CLI entry point
    ├── config.py
    ├── graph/
    │   ├── builder.py              # StateGraph wiring + compile + diagram
    │   ├── state.py                # CleanGraphState definition
    │   └── edges.py                # route_after_quality (retry logic)
    ├── nodes/
    │   ├── loader.py
    │   ├── cleaner.py
    │   ├── analyzer.py
    │   ├── reporter.py
    │   └── quality_check.py
    ├── services/
    │   ├── llm_service.py          # Gemini calls: get_cleaning_plan, get_analysis
    │   └── cleaning_service.py     # drop_duplicates, apply_plan
    └── evaluation/
        └── trajectory_evals.py     # strict match + LLM judge
```

## Requirements

- Python 3.10+
- A [Google AI Studio](https://aistudio.google.com/) API key (for Gemini)
- A [LangSmith](https://smith.langchain.com/) API key (for tracing)

## Setup

1. **Create the conda environment**

```bash
conda create -n cleangraph python=3.10
conda activate cleangraph
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Configure environment variables**

Copy `.env.example` to `.env` and fill in your keys:

```txt
GOOGLE_API_KEY=your-gemini-api-key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_AGENT_ID=cleangraph
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_DISABLE_RUN_COMPRESSION=true
```

`LANGSMITH_DISABLE_RUN_COMPRESSION=true` works around upload timeouts when tracing to some LangSmith endpoints — disable compression avoids the `write operation timed out` error on large trace payloads. If you don't hit timeout errors, this line is optional.

**Region note**: If your LangSmith account is not in the US region, set `LANGSMITH_ENDPOINT`:

| Region | Endpoint |
|---|---|
| GCP US (default) | `https://api.smith.langchain.com` |
| GCP EU | `https://eu.api.smith.langchain.com` |
| GCP APAC | `https://apac.api.smith.langchain.com` |
| AWS US | `https://aws.api.smith.langchain.com` |


## Quickstart

```bash
conda create -n cleangraph python=3.10 && conda activate cleangraph
pip install -r requirements.txt
# add your GOOGLE_API_KEY and LANGSMITH_API_KEY to .env
streamlit run app.py
```

## Usage

### Streamlit Frontend

```bash
streamlit run app.py
```

Upload a CSV, click **Run CleanGraph**, and inspect:
- **Key insights** — Gemini's analysis of the cleaned data
- **Cleaned data** — preview + download button
- **Cleaning log** — every operation performed
- **Trajectory evaluation** — strict match + LLM judge scores
- **Raw result** — the complete result dict (DataFrames summarized) plus the eval result

### CLI

```bash
python -m src.main
```

Edit `src/main.py` to point at your CSV path and thread ID.

## How Cleaning Works

1. **Deduplication** — exact duplicate rows are removed first.
2. **Plan generation** — Gemini receives the profile, 5 sample rows, and categorical value counts, and returns a JSON plan of per-column rules:
   ```json
   {
     "rules": [
       {"column": "Age", "valid_range": [0, 120], "null_fill": "median", "reason": "..."},
       {"column": "Gender", "value_map": {"male": "Male", "M": "Male"}, "valid_values": ["Male", "Female", "Other"], "null_fill": "mode", "reason": "..."}
     ]
   }
   ```
3. **Execution** — `cleaning_service.apply_plan` applies each rule deterministically:
   - Coerces currency-formatted strings (`"$1,200"`, `"7820 AED"`) to numeric before range checks
   - Applies `value_map` to normalize dirty variants to canonical form (case-insensitive; `null` in the map means "treat as missing")
   - Nulls values outside `valid_range` or outside `valid_values` (checked *after* `value_map`)
   - Fills nulls with `median`, `mean`, `mode`, or leaves them (`"none"`)
   - **Skips** any rule that would null more than 50% of a column
4. **Output** — cleaned data is saved to `data/{stem}_cleaned.csv`; the original file is never modified.

## Evaluation

Two complementary trajectory checks run against the LangGraph thread:

| Check | Mechanism | Purpose |
|---|---|---|
| **Strict match** | Deterministic comparison against the expected node sequence | Catches structural regressions — no LLM call, no tokens |
| **LLM judge** | `agentevals` LLM-as-judge on the node sequence | Flexible — tolerates the legitimate retry loop, assesses logical efficiency |

Both are returned by `evaluate_trajectory(graph, thread_id)`:

```python
{
  "strict_match": {"score": True, ...},
  "llm_judge": {"score": True, "comment": "...", ...}
}
```

## Traceability

With `LANGSMITH_TRACING=true`, every run is traced automatically:
- Each node execution is a run
- Each Gemini call is a nested LLM run
- `tags` and `metadata` (`csv_filename`, `session_id`) are attached for filtering
- View traces in LangSmith under your Agent → Tracing → `local` environment

### Trace Example

`trace/sample-trace.json` is a sanitized export of one LangSmith LLM run. It preserves the trace's structure and model metadata, while replacing prompt/response content and LangSmith identifiers with redaction placeholders. It is an example for inspecting the export format, not a replayable trace.

## Known Limitations

- **Per-run plan quality** — Gemini's proposed ranges and maps can be slightly off for a given dataset (e.g., an `Age` range that nulls 40% of rows). The 50% guard prevents total destruction, and the quality judge flags issues, but the cleaning quality still depends on the LLM's judgment. A bound-sanity warning (when a range nulls >15%) is a planned improvement.
- **In-memory checkpointer** — `InMemorySaver` loses state when the process restarts. Trajectory extraction requires the process to stay alive between `invoke` and `evaluate_trajectory`. For production, switch to a persistent checkpointer (e.g., SQLite).
- **Token cost** — each run makes 2–3 Gemini calls (cleaning plan, analysis, quality check, plus the LLM judge for evaluation). The max-1-retry cap bounds the worst case.

## Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| LLM | Gemini via `langchain-google-genai` |
| Data processing | pandas, numpy |
| Tracing | LangSmith |
| Evaluation | agentevals |
| Frontend | Streamlit |