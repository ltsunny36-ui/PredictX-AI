"""Exploratory Data Analysis (EDA) for the PredictX-AI dataset.

This script inspects the UCI AI4I 2020 Predictive Maintenance dataset
(`data/ai4i2020.csv`), prints beginner-friendly summaries to the terminal,
saves five exploratory charts into `analysis/charts/`, and generates
`analysis/analysis_summary.md` strictly from the observed results.

Only the six approved input features and the `Machine failure` target defined
in `PROJECT_SPEC.md` are treated as modeling features. Failure-mode columns
(such as TWF, HDF, PWF, OSF, RNF), if present, are summarized strictly for
exploratory understanding and are excluded from model inputs to avoid leakage.
"""

from pathlib import Path
import sys

import matplotlib

# Use a non-interactive backend so charts save cleanly even without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths and column definitions (aligned with PROJECT_SPEC.md)
# ---------------------------------------------------------------------------
ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
CHARTS_DIR = ANALYSIS_DIR / "charts"
SUMMARY_PATH = ANALYSIS_DIR / "analysis_summary.md"

TYPE_COLUMN = "Type"
TYPE_ORDER = ["L", "M", "H"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
ID_COLUMNS = ["UDI", "Product ID"]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_MODE_LABELS = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the AI4I 2020 CSV dataset and validate required columns."""
    if not data_path.exists():
        print(f"ERROR: Dataset not found at: {data_path}")
        print(
            "Please download the UCI AI4I 2020 Predictive Maintenance dataset "
            "and save it as 'data/ai4i2020.csv', then run this script again."
        )
        sys.exit(1)

    df = pd.read_csv(data_path)
    required = [TYPE_COLUMN, *NUMERIC_FEATURES, TARGET_COLUMN]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing expected columns in dataset: {missing_cols}")
        sys.exit(1)

    return df


def inspect_data_quality(df: pd.DataFrame) -> dict:
    """Check shape, dtypes, missing values, duplicates, and ID uniqueness."""
    missing_series = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())

    id_checks = {}
    for col in ID_COLUMNS:
        if col in df.columns:
            unique_count = int(df[col].nunique(dropna=False))
            total_count = int(len(df))
            id_checks[col] = {
                "unique_count": unique_count,
                "total_count": total_count,
                "is_unique": unique_count == total_count,
                "duplicate_ids": total_count - unique_count,
            }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_by_col": {col: int(cnt) for col, cnt in missing_series.items()},
        "total_missing": int(missing_series.sum()),
        "duplicate_rows": duplicate_rows,
        "id_checks": id_checks,
    }


def analyze_type_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Count machines and percentages across Type categories (L, M, H)."""
    counts = df[TYPE_COLUMN].value_counts(dropna=False)
    ordered_index = [t for t in TYPE_ORDER if t in counts.index]
    extra_index = [t for t in counts.index if t not in TYPE_ORDER]
    full_index = ordered_index + extra_index

    total = len(df)
    rows = []
    for machine_type in full_index:
        count = int(counts[machine_type])
        pct = (count / total) * 100 if total else 0.0
        rows.append({"Type": machine_type, "Count": count, "Percentage (%)": round(pct, 2)})

    return pd.DataFrame(rows)


def compute_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for the five numeric sensor features."""
    summary = df[NUMERIC_FEATURES].agg(
        ["count", "mean", "std", "min", "median", "max"]
    ).T
    summary["q25"] = df[NUMERIC_FEATURES].quantile(0.25)
    summary["q75"] = df[NUMERIC_FEATURES].quantile(0.75)
    ordered_cols = ["count", "mean", "std", "min", "q25", "median", "q75", "max"]
    summary = summary[ordered_cols]
    summary["count"] = summary["count"].astype(int)
    return summary.round(3)


def analyze_failures(df: pd.DataFrame) -> dict:
    """Analyze overall failure rate, rates by Type, and feature differences."""
    total = len(df)
    normal_count = int((df[TARGET_COLUMN] == 0).sum())
    failure_count = int((df[TARGET_COLUMN] == 1).sum())
    failure_pct = (failure_count / total) * 100 if total else 0.0

    # Failure rates grouped by machine Type
    type_stats = (
        df.groupby(TYPE_COLUMN, observed=False)[TARGET_COLUMN]
        .agg(total="count", failures="sum")
        .reset_index()
    )
    type_stats["failure_rate_pct"] = (
        (type_stats["failures"] / type_stats["total"]) * 100
    ).round(2)

    # Keep L, M, H in consistent order
    type_order_map = {name: idx for idx, name in enumerate(TYPE_ORDER)}
    type_stats["_order"] = type_stats[TYPE_COLUMN].map(
        lambda val: type_order_map.get(val, len(TYPE_ORDER))
    )
    type_stats = type_stats.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    # Compare mean and median sensor readings for normal (0) vs failed (1)
    grouped_mean = df.groupby(TARGET_COLUMN)[NUMERIC_FEATURES].mean().T
    grouped_median = df.groupby(TARGET_COLUMN)[NUMERIC_FEATURES].median().T
    comparison = pd.DataFrame(
        {
            "Normal Mean (0)": grouped_mean.get(0, np.nan),
            "Failed Mean (1)": grouped_mean.get(1, np.nan),
            "Mean Diff (1 - 0)": grouped_mean.get(1, np.nan) - grouped_mean.get(0, np.nan),
            "Normal Median (0)": grouped_median.get(0, np.nan),
            "Failed Median (1)": grouped_median.get(1, np.nan),
            "Median Diff (1 - 0)": grouped_median.get(1, np.nan) - grouped_median.get(0, np.nan),
        }
    ).round(3)

    # Correlations of numeric features with Machine failure
    corr_matrix = df[[*NUMERIC_FEATURES, TARGET_COLUMN]].corr()
    target_corr = corr_matrix[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(
        key=lambda s: s.abs(), ascending=False
    )

    return {
        "total": total,
        "normal_count": normal_count,
        "failure_count": failure_count,
        "normal_pct": round((normal_count / total) * 100 if total else 0.0, 2),
        "failure_pct": round(failure_pct, 2),
        "type_stats": type_stats,
        "comparison": comparison,
        "corr_matrix": corr_matrix,
        "target_corr": target_corr.round(4),
    }


def analyze_failure_modes(df: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize failure-mode indicator columns if present (exploratory only)."""
    present_modes = [col for col in FAILURE_MODE_COLUMNS if col in df.columns]
    if not present_modes:
        return None

    total_rows = len(df)
    total_failures = int((df[TARGET_COLUMN] == 1).sum())
    rows = []
    for col in present_modes:
        count = int((df[col] == 1).sum())
        pct_all = (count / total_rows) * 100 if total_rows else 0.0
        pct_failed = (count / total_failures) * 100 if total_failures else 0.0
        rows.append(
            {
                "Code": col,
                "Meaning": FAILURE_MODE_LABELS.get(col, col),
                "Count": count,
                "% of All Machines": round(pct_all, 2),
                "% of Failed Machines": round(pct_failed, 2),
            }
        )

    return pd.DataFrame(rows)


def save_chart(fig: plt.Figure, filename: str) -> Path:
    """Save a Matplotlib figure into `analysis/charts/` and close it."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CHARTS_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def create_charts(df: pd.DataFrame, failure_info: dict) -> list[Path]:
    """Generate the five required exploratory charts and save them as PNGs."""
    saved_paths: list[Path] = []

    # 1. Machine failure distribution (Normal vs Failed)
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["No Failure (0)", "Machine Failure (1)"]
    counts = [failure_info["normal_count"], failure_info["failure_count"]]
    pcts = [failure_info["normal_pct"], failure_info["failure_pct"]]
    colors = ["#4C78A8", "#E45756"]

    bars = ax.bar(labels, counts, color=colors, width=0.55)
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Machine Failure Distribution (Class Balance)", fontsize=13, pad=12)
    ax.set_ylabel("Number of Records")
    ax.set_ylim(0, max(counts) * 1.18 if max(counts) > 0 else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved_paths.append(save_chart(fig, "01_failure_distribution.png"))

    # 2. Failure rate by machine Type (L, M, H)
    type_stats = failure_info["type_stats"]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        type_stats[TYPE_COLUMN].astype(str),
        type_stats["failure_rate_pct"],
        color="#F58518",
        width=0.5,
    )
    for bar, (_, row) in zip(bars, type_stats.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{row['failure_rate_pct']:.2f}%\n({int(row['failures'])}/{int(row['total'])})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Failure Rate by Machine Type (L, M, H)", fontsize=13, pad=12)
    ax.set_xlabel("Machine Quality Type")
    ax.set_ylabel("Failure Rate (%)")
    max_rate = float(type_stats["failure_rate_pct"].max()) if not type_stats.empty else 1.0
    ax.set_ylim(0, max_rate * 1.25 if max_rate > 0 else 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved_paths.append(save_chart(fig, "02_failure_rate_by_type.png"))

    # 3. Histograms for all five numeric sensor features
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        values = df[col].dropna()
        ax.hist(values, bins=30, color="#4C78A8", edgecolor="white", alpha=0.85)
        ax.axvline(values.mean(), color="#E45756", linestyle="--", linewidth=1.5, label=f"Mean: {values.mean():.1f}")
        ax.axvline(values.median(), color="#54A24B", linestyle=":", linewidth=1.8, label=f"Median: {values.median():.1f}")
        ax.set_title(col, fontsize=11)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Hide the unused 6th subplot cell
    axes_flat[-1].axis("off")
    fig.suptitle("Distributions of Numeric Sensor Features", fontsize=14, fontweight="bold")
    saved_paths.append(save_chart(fig, "03_feature_histograms.png"))

    # 4. Healthy vs Failed boxplots for all five numeric features
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    normal_df = df[df[TARGET_COLUMN] == 0]
    failed_df = df[df[TARGET_COLUMN] == 1]

    for idx, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        bp = ax.boxplot(
            [normal_df[col].dropna(), failed_df[col].dropna()],
            tick_labels=["Normal (0)", "Failed (1)"],
            patch_artist=True,
        )
        for patch, color in zip(bp["boxes"], ["#4C78A8", "#E45756"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(col, fontsize=11)
        ax.set_ylabel(col)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes_flat[-1].axis("off")
    fig.suptitle("Operating Conditions: Normal (0) vs Failed (1) Machines", fontsize=14, fontweight="bold")
    saved_paths.append(save_chart(fig, "04_healthy_vs_failed_boxplots.png"))

    # 5. Correlation heatmap of numeric features and Machine failure
    corr = failure_info["corr_matrix"]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")

    short_labels = list(corr.columns)
    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(short_labels, fontsize=9)

    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    ax.set_title("Correlation Heatmap (Numeric Features & Machine Failure)", fontsize=13, pad=12)
    saved_paths.append(save_chart(fig, "05_correlation_heatmap.png"))

    return saved_paths


def dataframe_to_markdown_table(df: pd.DataFrame, include_index: bool = False) -> str:
    """Convert a DataFrame to a plain GitHub-flavored Markdown table."""
    work_df = df.reset_index() if include_index else df.copy()
    headers = [str(col) for col in work_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |",
    ]
    for _, row in work_df.iterrows():
        cells = [str(val) for val in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary_report(
    quality: dict,
    type_df: pd.DataFrame,
    numeric_summary: pd.DataFrame,
    failure_info: dict,
    failure_modes_df: pd.DataFrame | None,
    chart_paths: list[Path],
) -> None:
    """Write `analysis/analysis_summary.md` using only observed run results."""
    id_lines = []
    if quality["id_checks"]:
        for col, info in quality["id_checks"].items():
            status = "All unique" if info["is_unique"] else f"{info['duplicate_ids']} duplicate(s)"
            id_lines.append(
                f"- `{col}`: {info['unique_count']:,} unique values out of {info['total_count']:,} rows ({status})."
            )
    else:
        id_lines.append("- No `UDI` or `Product ID` identifier columns were present in the CSV.")

    missing_summary = (
        "No missing values were found in any column (0 missing entries total)."
        if quality["total_missing"] == 0
        else f"Total missing entries found: **{quality['total_missing']:,}**."
    )

    # Identify strongest absolute correlations with Machine failure from real numbers
    top_corr_lines = []
    for feat, corr_val in failure_info["target_corr"].dropna().items():
        direction = "higher" if corr_val > 0 else "lower"
        top_corr_lines.append(
            f"- `{feat}` (correlation `{corr_val:+.4f}`): failed machines tended to show {direction} values."
        )
    if not top_corr_lines:
        top_corr_lines.append("- Correlation could not be computed (for example, constant values).")

    if not failure_info["type_stats"].empty:
        highest_type_row = failure_info["type_stats"].sort_values(
            "failure_rate_pct", ascending=False
        ).iloc[0]
        highest_type_line = (
            f"- Highest observed failure rate by Type: **`{highest_type_row[TYPE_COLUMN]}`** "
            f"at **{highest_type_row['failure_rate_pct']:.2f}%** "
            f"({int(highest_type_row['failures']):,} failures out of {int(highest_type_row['total']):,} records)."
        )
    else:
        highest_type_line = "- No machine Type records were available."

    failure_mode_section = (
        "No failure-mode sub-columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) were present in this file."
        if failure_modes_df is None
        else (
            "The raw dataset includes specific failure-mode indicator columns. "
            "Per `PROJECT_SPEC.md`, these are **excluded from ML model training** to prevent data leakage, "
            "but they are helpful for understanding why failures happened:\n\n"
            + dataframe_to_markdown_table(failure_modes_df)
        )
    )

    dtype_df = pd.DataFrame(
        [
            {
                "Column": col,
                "Data Type": quality["dtypes"][col],
                "Missing Values": quality["missing_by_col"][col],
            }
            for col in quality["column_names"]
        ]
    )

    chart_bullets = "\n".join(
        f"- `{path.relative_to(PROJECT_ROOT).as_posix()}`" for path in chart_paths
    )

    report = f"""# PredictX-AI — Exploratory Data Analysis Summary

> Generated directly from running `analysis/analysis.py` on `data/ai4i2020.csv`.

## 1. Dataset Overview & Data Quality
- **Rows:** {quality['rows']:,}
- **Columns:** {quality['columns']}
- **Missing Values:** {missing_summary}
- **Exact Duplicate Rows:** {quality['duplicate_rows']:,}
{chr(10).join(id_lines)}

### Columns, Data Types & Missing Values
{dataframe_to_markdown_table(dtype_df)}

---

## 2. Machine Type Distribution (`L`, `M`, `H`)
{dataframe_to_markdown_table(type_df)}

---

## 3. Numeric Sensor Feature Distributions
{dataframe_to_markdown_table(numeric_summary, include_index=True)}

---

## 4. Machine Failure Analysis
- **Normal Machines (`Machine failure = 0`):** {failure_info['normal_count']:,} ({failure_info['normal_pct']:.2f}%)
- **Failed Machines (`Machine failure = 1`):** {failure_info['failure_count']:,} ({failure_info['failure_pct']:.2f}%)
- **What this means for beginners:** Machine failures are rare compared to normal operation (an imbalanced dataset), so simple overall accuracy alone can be misleading when evaluating a model.

### Failure Rate by Machine Type
{dataframe_to_markdown_table(failure_info['type_stats'])}

{highest_type_line}

### Operating Conditions: Normal vs. Failed Machines
{dataframe_to_markdown_table(failure_info['comparison'], include_index=True)}

### Correlation with `Machine failure` (Strongest to Weakest)
{chr(10).join(top_corr_lines)}

---

## 5. Failure-Mode Sub-Columns (Exploratory Context Only)
{failure_mode_section}

---

## 6. Generated Charts (`analysis/charts/`)
{chart_bullets}

![Failure Distribution](charts/01_failure_distribution.png)
![Failure Rate by Type](charts/02_failure_rate_by_type.png)
![Feature Histograms](charts/03_feature_histograms.png)
![Healthy vs Failed Boxplots](charts/04_healthy_vs_failed_boxplots.png)
![Correlation Heatmap](charts/05_correlation_heatmap.png)
"""
    SUMMARY_PATH.write_text(report, encoding="utf-8")


def print_console_report(
    quality: dict,
    type_df: pd.DataFrame,
    numeric_summary: pd.DataFrame,
    failure_info: dict,
    failure_modes_df: pd.DataFrame | None,
    chart_paths: list[Path],
) -> None:
    """Print readable EDA findings to stdout for quick terminal inspection."""
    print("=" * 65)
    print("PredictX-AI — Exploratory Data Analysis")
    print("=" * 65)
    print(f"Dataset shape: {quality['rows']:,} rows x {quality['columns']} columns")
    print(f"Total missing values: {quality['total_missing']:,}")
    print(f"Exact duplicate rows: {quality['duplicate_rows']:,}")
    for col, info in quality["id_checks"].items():
        print(
            f"ID check ({col}): {info['unique_count']:,}/{info['total_count']:,} unique "
            f"(duplicates: {info['duplicate_ids']:,})"
        )

    print("\n--- Columns & Missing Values ---")
    for col in quality["column_names"]:
        print(f"  {col}: dtype={quality['dtypes'][col]}, missing={quality['missing_by_col'][col]}")

    print("\n--- Machine Type Distribution ---")
    print(type_df.to_string(index=False))

    print("\n--- Numeric Sensor Summary Statistics ---")
    print(numeric_summary.to_string())

    print("\n--- Machine Failure Balance ---")
    print(f"  Normal (0): {failure_info['normal_count']:,} ({failure_info['normal_pct']:.2f}%)")
    print(f"  Failed (1): {failure_info['failure_count']:,} ({failure_info['failure_pct']:.2f}%)")

    print("\n--- Failure Rate by Type ---")
    print(failure_info["type_stats"].to_string(index=False))

    print("\n--- Operating Conditions: Normal (0) vs Failed (1) ---")
    print(failure_info["comparison"].to_string())

    print("\n--- Correlation with Machine failure ---")
    print(failure_info["target_corr"].to_string())

    if failure_modes_df is not None:
        print("\n--- Failure-Mode Columns (Exploratory Only, Excluded from Modeling) ---")
        print(failure_modes_df.to_string(index=False))

    print("\n--- Saved Charts ---")
    for path in chart_paths:
        print(f"  {path}")
    print(f"\nUpdated summary report: {SUMMARY_PATH}")


def main() -> None:
    """Run the full exploratory analysis pipeline."""
    df = load_dataset(DATA_PATH)
    quality = inspect_data_quality(df)
    type_df = analyze_type_distribution(df)
    numeric_summary = compute_numeric_summary(df)
    failure_info = analyze_failures(df)
    failure_modes_df = analyze_failure_modes(df)
    chart_paths = create_charts(df, failure_info)

    write_summary_report(
        quality=quality,
        type_df=type_df,
        numeric_summary=numeric_summary,
        failure_info=failure_info,
        failure_modes_df=failure_modes_df,
        chart_paths=chart_paths,
    )
    print_console_report(
        quality=quality,
        type_df=type_df,
        numeric_summary=numeric_summary,
        failure_info=failure_info,
        failure_modes_df=failure_modes_df,
        chart_paths=chart_paths,
    )


if __name__ == "__main__":
    main()
