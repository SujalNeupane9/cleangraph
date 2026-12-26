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
- **Golden comparison** — a deterministic evaluator compares pipeline-cleaned output against a golden reference dataset, reporting cell-level match rates, per-column breakdowns, and numeric tolerance match.
- **Charts** — Gemini proposes 2–4 chart specs (histogram, bar, line, box) alongside the insights; the Streamlit frontend renders them.
- **Streamlit frontend** — upload a CSV, run the pipeline, view insights, cleaned data, charts, cleaning log, evaluation scores, and the raw result dict.

## Project Structure

```
cleangraph/
├── app.py                          # Streamlit frontend
├── langgraph.json                  # LangGraph config
├── requirements.txt
├── .env                            # API keys (gitignored)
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
        ├── trajectory_evals.py     # strict match + LLM judge
        └── golden_eval.py          # golden-vs-cleaned cell comparison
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
LANGSMITH_HIDE_INPUTS=true
```

`LANGSMITH_DISABLE_RUN_COMPRESSION=true` works around upload timeouts when tracing to some LangSmith endpoints — disabling compression avoids the `write operation timed out` error on large trace payloads. `LANGSMITH_HIDE_INPUTS=true` prevents large inputs (such as DataFrames) from being included in trace payloads, which also reduces upload size and avoids timeout issues. If you don't hit timeout errors, these lines are optional.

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
- **Charts** — 2–4 charts proposed by Gemini (histogram, bar, line, box)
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

### Trajectory Evaluation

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

### Golden Dataset Evaluation

`src/evaluation/golden_eval.py` compares a pipeline-cleaned CSV against a golden reference dataset. It aligns rows on a primary key (`--key`), then reports:

| Metric | What it measures |
|---|---|
| **Row count match / delta** | Whether the pipeline preserved the expected number of rows |
| **Column set match** | Missing or extra columns vs. the golden schema |
| **Exact match rate** | Fraction of cells where cleaned == golden (nulls match nulls) |
| **Numeric tolerance match rate** | Fraction of numeric cells within ±5% relative / ±0.01 absolute |
| **Case-insensitive match rate** | For categorical columns — isolates casing differences from real mismatches |
| **Null preservation / invention** | Whether golden nulls were kept, and whether new nulls were introduced |
| **Per-column breakdown** | dtype match, exact/tolerance/CI rates, null counts for every column |

Usage:

```bash
python -m src.evaluation.golden_eval <golden.csv> <cleaned.csv> --key site_id --json-out result.json
```

#### How the tolerance threshold was chosen

The numeric tolerance is **±5% relative (`rtol=0.05`) plus ±0.01 absolute (`atol=0.01`)**, implemented via `np.isclose`. It is not an arbitrary number — it was chosen to match the **imputation noise floor** of the cleaning pipeline:

1. **Why tolerance is needed at all** — CleanGraph fills nulls with the column median (or mean/mode). The golden dataset has the *original* valid values. So even a perfectly reasonable imputation will not equal the golden cell. Exact match understates accuracy for imputed columns; tolerance match is the fair metric.
2. **Why ±5%** — median imputation can deviate from the original value by a small amount when the value distribution is tight. A ±5% band was chosen as the boundary between "imputation landed near the true value" (plausible, acceptable) and "something is systematically wrong" (unit conversion error, sentinel leak, scale mismatch).
3. **Why it does not mask real errors** — the tolerance is tight enough to reject:
   - **Unit/scale errors** — e.g., `data_traffic_gb` after TB→GB conversion differs from golden by far more than 5% (its tolerance match is 15.2%, not ~80%)
   - **Sentinel leaks** — `-999` or `1000000` values are orders of magnitude outside the band
   - **Over-nulling** — cells the golden kept but the cleaner nulled do not match
4. **`atol=0.01`** — handles near-zero values where `rtol` alone is meaningless (a relative tolerance on `0.0` matches nothing). `atol=0.01` lets tiny values match within a small absolute band.
5. **Sensitivity** — the threshold is a parameter (`_numeric_tolerance_match(..., rtol=0.05, atol=0.01)`). Lowering to `rtol=0.01` drops the rate (stricter); raising to `rtol=0.10` raises it (looser). The ±5% value was kept as the reporting default because it cleanly separates the columns that are "close" (`availability_pct` at 82.6% tolerance) from those that are "systematically off" (`data_traffic_gb` at 15.2%, `maintenance_cost_npr` at 0%).

## Testing

### Cross-Dataset Robustness Testing

CleanGraph was tested against five datasets with different schemas, scales, and messiness patterns:

| Dataset | Rows (in → out) | Columns | Quality Score | Charts | Issues Noted |
|---|---|---|---|---|---|
| `messy_employee_data` | 1000 → 988 | 25 | 9.0 | 4 | Age range nulled 42% (fixed in later runs); Salary outliers fixed via `valid_range` |
| `ecommerce_retail_transactions` | 12180 → 12000 | 13 | 9.0 | 4 | Date column stayed `object` (unhandled) |
| `multi_hospital_lab_results` | 1500 → 1500 | 7 | 9.0 | 4 (1 failed) | Grouped box chart not supported; date column unhandled; `-999` sentinel handled via `value_map` |
| `messy_company_employees` | 1227 → 1201 | 15 | 9.0 | 4 | Date columns unhandled; `employee_id` missing values left null by design |
| `telecom_network_operations_corrupted` | 53 → 52 | 15 | 9.0 | 4 | Date column unhandled; sentinel/text numeric values (`-999`, `"two"`, `"NIL"`, `?`) handled via `value_map` |

Across all five datasets the pipeline completed end-to-end, converted numeric columns correctly, normalized categorical variants via `value_map`, and scored ≥ 7 on the quality judge (no retry loops triggered). The trajectory evaluation passed (`strict_match` + `llm_judge`) on every run.

**Known gaps surfaced by testing**:
- **Date columns** are acknowledged by the LLM plan (`reason` mentions parsing) but not converted — `apply_plan` has no date-parsing branch.
- **Grouped box charts** (`box` with `value_column`) are not rendered correctly — the per-chart try/except catches the failure, so the chart is lost but the page doesn't crash.
- **Value map log count** includes no-op mappings (e.g., `"UPI" → "UPI"`), so `mapped N variant values` can look inflated.

### Golden Dataset Results

Two synthetic telecom datasets were created to evaluate cleaning accuracy against a known-clean reference.

**Golden Dataset** — `telecom_network_operations_golden_dataset_50.csv`: 50 records, 15 columns (numerical, categorical, date, boolean-like, text), with controlled irregularities (missing values, duplicate records, inconsistent categorical values, mixed date formats).

**Corrupted Challenge Dataset** — `telecom_network_operations_corrupted_challenge.csv`: derived from the golden by injecting harder issues — invalid/ambiguous date formats, mixed units and currency, invalid numerics and sentinel values, misspelled categoricals, conflicting statuses, near-duplicates, inconsistent booleans.

The corrupted dataset was run through CleanGraph, and the cleaned output was compared against the golden on `site_id`:

| Metric | Value |
|---|---|
| Row count (golden → cleaned) | 50 → 52 (+2) |
| Rows aligned on `site_id` | 45 in both, 4 only in golden, 5 only in cleaned |
| Overall exact match rate | 23.6% |
| Overall numeric tolerance match (±5%) | 36.2% |
| Overall case-insensitive match | 32.0% |

**Per-column highlights**:

| Column | Exact | Tolerance | CI | Interpretation |
|---|---|---|---|---|
| `availability_pct` | 0.130 | **0.826** | — | Median imputation lands close to golden values |
| `outage_count` | 0.435 | 0.435 | — | Moderate match |
| `site_type` | 0.457 | — | 0.457 | `value_map` partly aligned with golden |
| `operational_status` | 0.130 | — | 0.413 | CI 3× exact — mismatches are mostly casing |
| `data_traffic_gb` | 0.109 | 0.152 | — | Unit conversion (TB→GB) diverges from golden |
| `maintenance_cost_npr` | 0.000 | — | — | Systematic mismatch (scale/units) |
| `report_date` | 0.326 | — | 0.326 | Date not parsed; format differs from golden |

```
NOTE: CI = Case Insensitive Match
```

**Findings**:
- **4 golden rows missing from cleaned** — duplicate removal or `site_id` alteration dropped records that exist in the golden
- **`maintenance_cost_npr` 0% exact** — systematic scale/unit mismatch, not random imputation variance
- **`operational_status` CI 41.3% vs exact 13%** — most mismatches are canonical-form casing differences
- **Exact match is low by design** — the cleaner imputes nulls with median/mode, while the golden has original values; tolerance match (with the ±5% threshold explained above) and the per-column breakdown are the fairer metrics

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
- **Date columns not parsed** — `apply_plan` has no date-parsing branch; date columns remain `object` with mixed formats even when the plan acknowledges the issue.
- **Grouped box charts not supported** — a `box` spec with `value_column` (spread of a numeric column by category) fails to render; the per-chart try/except prevents a crash but the chart is lost.
- **Row loss on dedupe** — the golden comparison showed 4 golden rows missing from cleaned output; duplicate removal can drop near-duplicates that are legitimate records.
- **Scale/unit mismatches** — columns like `maintenance_cost_npr` and `data_traffic_gb` show systematic differences from golden, suggesting unit conversion or scale handling gaps.
- **In-memory checkpointer** — `InMemorySaver` loses state when the process restarts. Trajectory extraction requires the process to stay alive between `invoke` and `evaluate_trajectory`. For production, switch to a persistent checkpointer (e.g., SQLite).
- **Token cost** — each run makes 2–3 Gemini calls (cleaning plan, analysis, quality check, plus the LLM judge for evaluation). The max-1-retry cap bounds the worst case.

## Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| LLM | Gemini via `langchain-google-genai` |
| Data processing | pandas, numpy |
| Charting | matplotlib |
| Tracing | LangSmith |
| Evaluation | agentevals, custom golden comparator |
| Frontend | Streamlit |


## Screenshots

![CleanGraph Streamlit interface](assets/pic1.png)

![CleanGraph results and evaluation](assets/pic2.png)

![CleanGraph results and evaluation](assets/pic3.png)

![CleanGraph results and evaluation](assets/pic4.png)

![CleanGraph results and evaluation](assets/pic5.png)