"""Exploratory data analysis script for CSV files in data/.

Usage:
    .venv/bin/python explore.py
    .venv/bin/python explore.py data/ai4i2020.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FAILURE_TARGET = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SENSOR_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def find_csv_files(targets: list[str]) -> list[Path]:
    if targets:
        paths = [Path(t) for t in targets]
    else:
        data_dir = Path(__file__).resolve().parent / "data"
        paths = sorted(data_dir.glob("*.csv"))
    return [p for p in paths if p.is_file()]


def has_utf8_bom(path: Path) -> bool:
    return path.read_bytes()[:3] == b"\xef\xbb\xbf"


def print_overview(df: pd.DataFrame, path: Path) -> None:
    size_kb = path.stat().st_size / 1024
    bom_note = "UTF-8 with BOM (read using utf-8-sig)" if has_utf8_bom(path) else "UTF-8"
    print(f"File     : {path}")
    print(f"Size     : {size_kb:,.1f} KB")
    print(f"Encoding : {bom_note}")
    print(f"Shape    : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Memory   : {df.memory_usage(deep=True).sum() / 1024:,.1f} KB")


def print_schema(df: pd.DataFrame) -> None:
    section("1. Schema & Column Overview")
    rows = []
    for col in df.columns:
        s = df[col]
        sample_vals = ", ".join(str(v) for v in s.dropna().unique()[:3])
        if len(sample_vals) > 36:
            sample_vals = sample_vals[:33] + "..."
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null": int(s.notna().sum()),
                "nulls": int(s.isna().sum()),
                "null_%": round(float(s.isna().mean() * 100), 2),
                "unique": int(s.nunique(dropna=True)),
                "sample_values": sample_vals,
            }
        )
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))


def print_data_quality(df: pd.DataFrame) -> None:
    section("2. Data Quality Checks")
    total_nulls = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    print(f"Total missing cells : {total_nulls:,}")
    print(f"Exact duplicate rows: {dup_rows:,}")

    id_candidates = [c for c in df.columns if "id" in c.lower() or c.upper() == "UDI"]
    for col in id_candidates:
        dups = int(df[col].duplicated().sum())
        print(f"Duplicate '{col}' values: {dups:,}")

    whitespace_cols = []
    for col in df.columns:
        if any(str(c) != str(c).strip() for c in [col]):
            whitespace_cols.append(col)
    if whitespace_cols:
        print(f"Columns with leading/trailing whitespace: {whitespace_cols}")


def print_preview(df: pd.DataFrame) -> None:
    section("3. First 5 Rows")
    print(df.head(5).to_string(index=False))


def print_numeric_summary(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        return
    section("4. Numeric Summary & IQR Outliers")
    stats = num_df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats["skew"] = num_df.skew(numeric_only=True)

    iqr_outliers = []
    for col in num_df.columns:
        s = num_df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            iqr_outliers.append(0)
        else:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_outliers.append(int(((s < lower) | (s > upper)).sum()))
    stats["iqr_outliers"] = iqr_outliers

    print(stats.round(3).to_string())


def print_categorical_summary(df: pd.DataFrame) -> None:
    cat_cols = [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique(dropna=True) <= 5
    ]
    if not cat_cols:
        return
    section("5. Categorical & Low-Cardinality Columns")
    for col in cat_cols:
        n_unique = df[col].nunique(dropna=True)
        if n_unique > 20:
            print(f"\n- {col} ({n_unique:,} unique values; showing top 5)")
        else:
            print(f"\n- {col} ({n_unique:,} unique values)")
        vc = df[col].value_counts(dropna=False).head(5)
        pct = (vc / len(df) * 100).round(2)
        out = pd.DataFrame({"count": vc, "percent_%": pct})
        print(out.to_string())


def print_correlations(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include=[np.number])
    # Exclude constant columns and high-cardinality sequential IDs if named UDI
    cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) > 1]
    if len(cols) < 2:
        return
    section("6. Correlation Matrix (Pearson)")
    corr = num_df[cols].corr()
    print(corr.round(3).to_string())

    pairs = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            val = corr.loc[c1, c2]
            if not np.isnan(val):
                pairs.append((abs(val), val, c1, c2))
    pairs.sort(reverse=True)
    print("\nTop correlated pairs (|r|):")
    for _, val, c1, c2 in pairs[:10]:
        print(f"  {c1}  <->  {c2} : {val:+.3f}")


def print_ai4i_diagnostics(df: pd.DataFrame) -> None:
    required = set([FAILURE_TARGET] + FAILURE_MODES)
    if not required.issubset(df.columns):
        return

    section("7. Predictive Maintenance Diagnostics (AI4I 2020)")

    # Target balance
    vc = df[FAILURE_TARGET].value_counts().sort_index()
    total = len(df)
    print("Target class balance ('Machine failure'):")
    for label, count in vc.items():
        print(f"  {label}: {count:,} ({count / total * 100:.2f}%)")
    if len(vc) == 2 and vc.iloc[1] > 0:
        print(f"  Imbalance ratio (0:1): {vc.iloc[0] / vc.iloc[1]:.1f}:1")

    # Failure modes
    print("\nFailure mode breakdown:")
    mode_sum = df[FAILURE_MODES].sum(axis=1)
    for mode in FAILURE_MODES:
        cnt = int(df[mode].sum())
        mf_when_mode = int((df.loc[df[mode] == 1, FAILURE_TARGET] == 1).sum())
        print(
            f"  {mode}: {cnt:,} ({cnt / total * 100:.2f}%) | "
            f"Machine failure==1: {mf_when_mode}/{cnt}"
        )

    # Edge cases / mismatches
    no_mode_but_failed = int(((df[FAILURE_TARGET] == 1) & (mode_sum == 0)).sum())
    mode_but_not_failed = int(((df[FAILURE_TARGET] == 0) & (mode_sum > 0)).sum())
    multi_mode = int((mode_sum > 1).sum())
    print("\nLabel consistency checks:")
    print(f"  Machine failure==1 with NO mode flag set : {no_mode_but_failed}")
    print(f"  Machine failure==0 with mode flag(s) set : {mode_but_not_failed}")
    print(f"  Rows with multiple failure modes (>1)    : {multi_mode}")
    if mode_but_not_failed > 0:
        sample = df.loc[
            (df[FAILURE_TARGET] == 0) & (mode_sum > 0),
            ["UDI", "Product ID", "Type", FAILURE_TARGET] + FAILURE_MODES,
        ]
        if len(sample) > 0:
            active_modes = sample[FAILURE_MODES].sum().to_dict()
            print(f"  Active flags when Machine failure==0     : {active_modes}")

    # Product ID prefix vs Type
    if "Product ID" in df.columns and "Type" in df.columns:
        mismatch = int((df["Product ID"].str[0] != df["Type"]).sum())
        print(f"  Product ID prefix != Type mismatches     : {mismatch}")

    # Failure rate by Type
    if "Type" in df.columns:
        print("\nFailure rate by product Type:")
        by_type = (
            df.groupby("Type")[FAILURE_TARGET]
            .agg(total="count", failures="sum", failure_rate="mean")
            .assign(failure_rate_pct=lambda x: (x["failure_rate"] * 100).round(2))
            .drop(columns=["failure_rate"])
        )
        print(by_type.to_string())

    # Sensor stats by failure
    present_sensors = [c for c in SENSOR_COLS if c in df.columns]
    if present_sensors:
        print("\nSensor medians & means grouped by Machine failure:")
        grouped = df.groupby(FAILURE_TARGET)[present_sensors].agg(["mean", "median"]).T
        print(grouped.round(2).to_string())

    # Physics-inspired derived feature checks (not saved to CSV)
    if set(SENSOR_COLS).issubset(df.columns):
        derived = pd.DataFrame(
            {
                "Temp diff [K]": df["Process temperature [K]"] - df["Air temperature [K]"],
                "Power [W]": df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2 * np.pi / 60),
                "Wear x Torque [min*Nm]": df["Tool wear [min]"] * df["Torque [Nm]"],
                FAILURE_TARGET: df[FAILURE_TARGET],
            }
        )
        print("\nPhysics-inspired derived features (mean & median by Machine failure):")
        print(
            derived.groupby(FAILURE_TARGET)[
                ["Temp diff [K]", "Power [W]", "Wear x Torque [min*Nm]"]
            ]
            .agg(["mean", "median"])
            .T.round(2)
            .to_string()
        )

    section("8. Modeling Takeaways")
    print("- Drop 'UDI' and 'Product ID' for modeling (row/part identifiers, not physics).")
    print("- Drop TWF, HDF, PWF, OSF, RNF when predicting 'Machine failure' (target leakage).")
    print("- Use stratified splits and PR-AUC / F1 / recall (not accuracy) due to imbalance.")
    print("- Consider engineering: temp_diff, mechanical_power_W, and tool_wear * torque.")
    print("- Encode 'Type' (ordinal L < M < H or one-hot) before training.")


def explore_csv(path: Path) -> None:
    print(f"\n{'#' * 72}")
    print(f"EXPLORING: {path}")
    print("#" * 72)

    df = pd.read_csv(path, encoding="utf-8-sig")
    print_overview(df, path)
    print_schema(df)
    print_data_quality(df)
    print_preview(df)
    print_numeric_summary(df)
    print_categorical_summary(df)
    print_correlations(df)
    print_ai4i_diagnostics(df)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explore CSV files in data/ (or specified file paths)."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional CSV file path(s). Defaults to all *.csv files in ./data/.",
    )
    args = parser.parse_args()

    csv_files = find_csv_files(args.files)
    if not csv_files:
        raise SystemExit("No CSV files found to explore.")

    for csv_path in csv_files:
        explore_csv(csv_path)


if __name__ == "__main__":
    main()
