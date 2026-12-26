# src/evaluation/golden_eval.py
"""
Compare a CleanGraph-cleaned output against a golden reference dataset.

Usage:
    python -m src.evaluation.golden_eval path/to/golden.csv path/to/cleaned.csv
    python -m src.evaluation.golden_eval path/to/golden.csv path/to/cleaned.csv --key site_id
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np


def _align(df_a: pd.DataFrame, df_b: pd.DataFrame, key: str | None):
    if key and key in df_a.columns and key in df_b.columns:
        a = df_a.set_index(key)
        b = df_b.set_index(key)
        common = a.index.intersection(b.index).sort_values()
        a_aligned = a.loc[common].reset_index(drop=True)
        b_aligned = b.loc[common].reset_index(drop=True)
        return (
            a_aligned,
            b_aligned,
            {
                "aligned_on": key,
                "rows_in_both": int(len(common)),
                "rows_only_in_first": int(len(a.index.difference(b.index))),
                "rows_only_in_second": int(len(b.index.difference(a.index))),
            },
        )


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _cell_matches(a: pd.Series, b: pd.Series) -> pd.Series:
    """Element-wise match: equal values OR both null."""
    return (a == b) | (a.isna() & b.isna())


def _numeric_tolerance_match(
    a: pd.Series, b: pd.Series, rtol: float = 0.05, atol: float = 0.01
) -> pd.Series:
    """Element-wise match within relative/absolute tolerance; nulls match nulls."""
    both_null = a.isna() & b.isna()
    one_null = a.isna() ^ b.isna()
    close = np.isclose(
        pd.to_numeric(a, errors="coerce"),
        pd.to_numeric(b, errors="coerce"),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    return both_null | (~one_null & close)


def compare(golden_path: str, cleaned_path: str, key: str | None = None) -> dict:
    golden = pd.read_csv(golden_path)
    cleaned = pd.read_csv(cleaned_path)

    # Column set comparison
    golden_cols = list(golden.columns)
    cleaned_cols = list(cleaned.columns)
    cols_missing = [c for c in golden_cols if c not in cleaned_cols]
    cols_extra = [c for c in cleaned_cols if c not in golden_cols]
    shared_cols = [c for c in golden_cols if c in cleaned_cols]

    # Row alignment
    g_aligned, c_aligned, align_info = _align(golden, cleaned, key)

    # If aligned on key, the key is now the index — exclude it from column comparison
    if key and key in shared_cols:
        shared_cols = [c for c in shared_cols if c != key]

    # Per-column metrics
    per_column = {}
    for col in shared_cols:
        g = g_aligned[col]
        c = c_aligned[col]

        exact = _cell_matches(c, g)
        exact_rate = float(exact.mean()) if len(exact) else None

        col_info = {
            "dtype_golden": str(g.dtype),
            "dtype_cleaned": str(c.dtype),
            "dtype_match": str(g.dtype) == str(c.dtype),
            "exact_match_rate": exact_rate,
            "golden_nulls": int(g.isna().sum()),
            "cleaned_nulls": int(c.isna().sum()),
        }

        # Null preservation / invention
        golden_null_mask = g.isna()
        cleaned_null_mask = c.isna()
        if golden_null_mask.any():
            col_info["null_preservation_rate"] = float(
                (golden_null_mask & cleaned_null_mask).sum() / golden_null_mask.sum()
            )
        else:
            col_info["null_preservation_rate"] = None
        non_null_golden = (~golden_null_mask).sum()
        if non_null_golden:
            col_info["null_invention_rate"] = float(
                (~golden_null_mask & cleaned_null_mask).sum() / non_null_golden
            )
        else:
            col_info["null_invention_rate"] = None

        # Numeric tolerance
        if _is_numeric(g) and _is_numeric(c):
            tol = _numeric_tolerance_match(c, g)
            col_info["tolerance_match_rate"] = float(tol.mean())
        else:
            col_info["tolerance_match_rate"] = None

        # Categorical (object dtype) case-insensitive match
        if not _is_numeric(g) and not _is_numeric(c):
            g_str = g.astype(str).str.strip().str.lower()
            c_str = c.astype(str).str.strip().str.lower()
            ci = (g_str == c_str) | (g.isna() & c.isna())
            col_info["case_insensitive_match_rate"] = float(ci.mean())
        else:
            col_info["case_insensitive_match_rate"] = None

        per_column[col] = col_info

    # Aggregate metrics
    total_cells = 0
    total_exact = 0
    total_tol = 0
    tol_cells = 0
    cat_cells = 0
    cat_match = 0

    for col, info in per_column.items():
        n = len(g_aligned)
        total_cells += n
        total_exact += int(round((info["exact_match_rate"] or 0) * n))
        if info["tolerance_match_rate"] is not None:
            total_tol += int(round(info["tolerance_match_rate"] * n))
            tol_cells += n
        if info["case_insensitive_match_rate"] is not None:
            cat_match += int(round(info["case_insensitive_match_rate"] * n))
            cat_cells += n

    overall = {
        "row_count_golden": int(len(golden)),
        "row_count_cleaned": int(len(cleaned)),
        "row_count_delta": int(len(cleaned) - len(golden)),
        "row_count_match": len(cleaned) == len(golden),
        "columns_match": set(cleaned_cols) == set(golden_cols),
        "columns_missing": cols_missing,
        "columns_extra": cols_extra,
        "alignment": align_info,
        "overall_exact_match_rate": total_exact / total_cells if total_cells else None,
        "overall_tolerance_match_rate": total_tol / tol_cells if tol_cells else None,
        "overall_case_insensitive_match_rate": cat_match / cat_cells if cat_cells else None,
    }

    return {"overall": overall, "per_column": per_column}


def _print_report(result: dict):
    o = result["overall"]
    print("=" * 70)
    print("GOLDEN EVALUATION REPORT")
    print("=" * 70)
    print(f"Row count (golden):   {o['row_count_golden']}")
    print(f"Row count (cleaned):  {o['row_count_cleaned']}")
    print(f"Row count delta:      {o['row_count_delta']}")
    print(f"Row count match:      {o['row_count_match']}")
    print(f"Columns match:        {o['columns_match']}")
    if o["columns_missing"]:
        print(f"  Missing columns:    {o['columns_missing']}")
    if o["columns_extra"]:
        print(f"  Extra columns:      {o['columns_extra']}")
    print(f"Alignment:            {o['alignment']}")
    print()
    print(f"Overall exact match:            {o['overall_exact_match_rate']:.4f}")
    print(f"Overall tolerance match:        {o['overall_tolerance_match_rate']:.4f}")
    print(f"Overall case-insensitive match: {o['overall_case_insensitive_match_rate']:.4f}")
    print()
    print("PER-COLUMN BREAKDOWN")
    print("-" * 70)
    header = f"{'column':<25} {'dtype':<6} {'exact':<7} {'tol':<7} {'ci':<7} {'g_null':<7} {'c_null':<7}"
    print(header)
    for col, info in result["per_column"].items():
        tol = info["tolerance_match_rate"]
        ci = info["case_insensitive_match_rate"]
        print(
            f"{col:<25} "
            f"{'OK' if info['dtype_match'] else 'DIFF':<6} "
            f"{(info['exact_match_rate'] or 0):<7.3f} "
            f"{(tol if tol is not None else float('nan')):<7.3f} "
            f"{(ci if ci is not None else float('nan')):<7.3f} "
            f"{info['golden_nulls']:<7} "
            f"{info['cleaned_nulls']:<7}"
        )


def _cli():
    parser = argparse.ArgumentParser(description="Compare cleaned CSV against golden CSV")
    parser.add_argument("golden", help="Path to golden dataset CSV")
    parser.add_argument("cleaned", help="Path to cleaned CSV")
    parser.add_argument(
        "--key",
        default=None,
        help="Primary key column to align on (e.g., site_id). If omitted, aligns positionally.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full JSON result",
    )
    args = parser.parse_args()

    result = compare(args.golden, args.cleaned, key=args.key)
    _print_report(result)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
        print(f"\nFull JSON written to {args.json_out}")


if __name__ == "__main__":
    _cli()


# ======================================================================
# GOLDEN EVALUATION REPORT
# ======================================================================
# Row count (golden):   50
# Row count (cleaned):  52
# Row count delta:      2
# Row count match:      False
# Columns match:        True
# Alignment:            {'aligned_on': 'site_id', 'rows_in_both': 45, 'rows_only_in_first': 4, 'rows_only_in_second': 5}

# Overall exact match:            0.2360
# Overall tolerance match:        0.3623
# Overall case-insensitive match: 0.3199

# PER-COLUMN BREAKDOWN
# ----------------------------------------------------------------------
# column                    dtype  exact   tol     ci      g_null  c_null 
# city                      OK     0.217   nan     0.217   1       1      
# site_type                 OK     0.457   nan     0.457   0       1      
# report_date               OK     0.326   nan     0.326   0       0      
# network_generation        OK     0.413   nan     0.413   0       1      
# availability_pct          OK     0.130   0.826   nan     0       0      
# data_traffic_gb           OK     0.109   0.152   nan     0       0      
# power_consumption_kwh     OK     0.196   0.239   nan     0       0      
# active_alarms             DIFF   0.261   0.261   nan     0       0      
# operational_status        OK     0.130   nan     0.413   0       2      
# maintenance_cost_npr      DIFF   0.000   nan     nan     0       0      
# grid_connected            OK     0.261   nan     0.261   1       2      
# technician_rating         OK     0.217   0.261   nan     1       0      
# outage_count              DIFF   0.435   0.435   nan     0       0      
# maintenance_notes         OK     0.152   nan     0.152   0       1      

# Full JSON written to data\golden-data-test\golden_eval_result.json