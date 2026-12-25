# src/services/cleaning_service.py
import pandas as pd
import numpy as np


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, f"Removed {before - len(df)} duplicate rows"


def apply_plan(df: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, list[str]]:
    """Apply an LLM-generated plan. Plan is generic — rules reference columns by name,
    discovered from the profile, not hardcoded."""
    log = []
    df = df.copy()

    for rule in plan.get("rules", []):
        col = rule.get("column")
        if col not in df.columns:
            log.append(f"Skipped unknown column: {col}")
            continue

        # Coerce to numeric if the plan expects numeric handling
        # (either a range check or a median/mean fill).
        # Strip currency symbols, commas, and currency codes before parsing.
        wants_numeric = (
            rule.get("valid_range") is not None
            or rule.get("null_fill") in ("median", "mean")
        )
        if wants_numeric and df[col].dtype == "object":
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r"[,$]", "", regex=True)
                .str.replace(r"\s*(AED|USD|EUR|GBP)\s*", "", regex=True)
                .str.strip()
            )
            df[col] = df[col].replace({"nan": np.nan, "": np.nan, "None": np.nan})
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Apply value_map: normalize dirty variants to canonical form.
        # Works on both object and numeric columns — float values are
        # stringified with trailing ".0" stripped so "-1.0" matches "-1".
        # Collapse case-variant keys to avoid double-counting, and compare
        # against a snapshot of the original values so rewritten values are
        # not matched again.
        value_map = rule.get("value_map")
        if value_map:
            collapsed = {}
            for k, v in value_map.items():
                collapsed[str(k).strip().lower()] = v

            original = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .str.replace(r"\.0$", "", regex=True)
            )
            n_mapped = 0
            for dirty_lower, canonical in collapsed.items():
                variant_mask = original == dirty_lower
                count = int(variant_mask.sum())
                if count > 0:
                    df.loc[variant_mask, col] = canonical  # None -> NaN
                    n_mapped += count
            if n_mapped:
                log.append(f"{col}: mapped {n_mapped} variant values via value_map")

        # Null out invalid values
        mask = pd.Series(False, index=df.index)
        if rule.get("valid_range") and pd.api.types.is_numeric_dtype(df[col]):
            low, high = rule["valid_range"]
            if low is not None:
                mask |= df[col] < low
            if high is not None:
                mask |= df[col] > high
        if rule.get("valid_values"):
            valid = [str(v).lower() for v in rule["valid_values"]]
            mask |= ~df[col].astype(str).str.lower().isin(valid)

        n_bad = int(mask.sum())
        n_total = len(df)
        if n_bad > n_total * 0.5:
            log.append(f"{col}: SKIPPED — {n_bad}/{n_total} ({n_bad/n_total:.0%}) would be nulled")
            continue

        if n_bad:
            df.loc[mask, col] = np.nan
            log.append(f"{col}: {n_bad} invalid values set to NaN")

        # Fill nulls
        fill = rule.get("null_fill")
        if fill in ("median", "mean", "mode"):
            n_null = int(df[col].isnull().sum())
            if fill in ("median", "mean"):
                if not pd.api.types.is_numeric_dtype(df[col]):
                    log.append(f"{col}: skipped {fill} fill (non-numeric)")
                    continue
                value = df[col].median() if fill == "median" else df[col].mean()
                df[col] = df[col].fillna(value)
            else:
                m = df[col].mode()
                if not m.empty:
                    df[col] = df[col].fillna(m[0])
            log.append(f"{col}: filled {n_null} nulls with {fill}")

    return df, log