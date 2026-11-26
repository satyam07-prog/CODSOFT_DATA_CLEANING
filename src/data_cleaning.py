"""
CODSOFT Data Analytics Internship - Task 1: Data Cleaning & Preprocessing
=========================================================================

End-to-end data cleaning, preprocessing, validation, and visual reporting pipeline
for the Sample Superstore raw dataset (`dataset/raw_dataset.csv`).

Pipeline stages:
    1. Dataset Import & Inspection
    2. Data Cleaning (embedded table separation, duplicates, text normalization,
       data type correction, missing value imputation, IQR outlier handling)
    3. Data Preprocessing (column standardization, unnecessary column removal,
       feature engineering, and dataset validation)
    4. Export & Visualizations (cleaned CSV, dynamic text report, quality charts)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for clean script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Configuration & Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_dataset.csv"
REPORT_PATH = OUTPUT_DIR / "cleaning_report.txt"


def print_section(title: str) -> None:
    """Print a clean, readable section banner in the terminal."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


# ---------------------------------------------------------------------------
# Stage 1: Dataset Import & Inspection
# ---------------------------------------------------------------------------
def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset from disk into a Pandas DataFrame."""
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {file_path}")
    return pd.read_csv(file_path)


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Perform thorough initial inspection of the raw dataset and print summaries.

    Returns a dictionary of dynamically computed raw dataset metrics.
    """
    print_section("1. DATASET IMPORT & INITIAL INSPECTION")

    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"\nColumns ({len(df.columns)}):")
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx:>2}. {col} ({df[col].dtype})")

    print("\nFirst 10 rows of raw dataset:")
    with pd.option_context("display.max_columns", 10, "display.width", 120):
        print(df.head(10))

    print("\nStatistical summary (raw dataset):")
    with pd.option_context("display.max_columns", 12, "display.width", 120):
        print(df.describe(include="all").round(2))

    missing_by_col = df.isna().sum()
    missing_pct_by_col = (df.isna().mean() * 100).round(2)
    total_missing = int(missing_by_col.sum())

    print("\nMissing values per column (raw):")
    missing_summary = pd.DataFrame(
        {"missing_count": missing_by_col, "missing_pct": missing_pct_by_col}
    )
    print(missing_summary[missing_summary["missing_count"] > 0])
    print(f"Total missing cells in raw dataset: {total_missing:,}")

    exact_duplicates = int(df.duplicated().sum())
    non_numeric_row_ids = int((~df["Row ID"].astype(str).str.isdigit()).sum())
    print(f"\nExact full-row duplicates in raw dataset: {exact_duplicates:,}")
    print(f"Non-numeric 'Row ID' entries (embedded auxiliary rows): {non_numeric_row_ids:,}")

    return {
        "raw_rows": int(df.shape[0]),
        "raw_cols": int(df.shape[1]),
        "raw_columns": list(df.columns),
        "raw_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "raw_missing_by_col": {col: int(val) for col, val in missing_by_col.items()},
        "raw_missing_total": total_missing,
        "raw_exact_duplicates": exact_duplicates,
        "raw_non_numeric_row_ids": non_numeric_row_ids,
        "raw_memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 3),
    }


# ---------------------------------------------------------------------------
# Stage 2: Data Cleaning
# ---------------------------------------------------------------------------
def _clean_text_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Strip leading/trailing whitespace and collapse repeated spaces in string columns.

    Returns the updated DataFrame and the count of values modified.
    """
    df = df.copy()
    modified_cells = 0
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            non_null = df[col].notna()
            original = df.loc[non_null, col].astype(str)
            cleaned = original.str.strip().str.replace(r"\s+", " ", regex=True)
            changed = int((original != cleaned).sum())
            if changed > 0:
                df.loc[non_null, col] = cleaned
                modified_cells += changed
    return df, modified_cells


def _format_postal_code(series: pd.Series) -> tuple[pd.Series, int]:
    """
    Convert numeric postal codes into zero-padded 5-digit strings while keeping nulls.

    Returns the formatted Series and count of codes that required leading-zero padding.
    """
    padded_count = 0
    formatted_values = []
    for val in series:
        if pd.isna(val):
            formatted_values.append(np.nan)
        else:
            code_str = str(int(float(val)))
            if len(code_str) < 5:
                padded_count += 1
            formatted_values.append(code_str.zfill(5))
    return pd.Series(formatted_values, index=series.index, dtype="object"), padded_count


def _impute_postal_codes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Impute missing postal codes hierarchically:
        1. Mode within (City, State)
        2. Mode within State
        3. Explicit 'Unknown' fallback if no reference exists in the dataset
    """
    df = df.copy()
    missing_mask = df["Postal Code"].isna()
    initial_missing = int(missing_mask.sum())

    if initial_missing == 0:
        return df, {"initial_missing": 0, "imputed_by_city_state": 0, "imputed_by_state": 0, "imputed_unknown": 0}

    city_state_modes = (
        df.dropna(subset=["Postal Code"])
        .groupby(["City", "State"])["Postal Code"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
    )
    state_modes = (
        df.dropna(subset=["Postal Code"])
        .groupby("State")["Postal Code"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
    )

    by_city_state = 0
    by_state = 0
    by_unknown = 0

    for idx in df[missing_mask].index:
        city = df.at[idx, "City"]
        state = df.at[idx, "State"]
        candidate = city_state_modes.get((city, state), np.nan)
        if pd.notna(candidate):
            df.at[idx, "Postal Code"] = candidate
            by_city_state += 1
            continue

        candidate = state_modes.get(state, np.nan)
        if pd.notna(candidate):
            df.at[idx, "Postal Code"] = candidate
            by_state += 1
            continue

        df.at[idx, "Postal Code"] = "Unknown"
        by_unknown += 1

    return df, {
        "initial_missing": initial_missing,
        "imputed_by_city_state": by_city_state,
        "imputed_by_state": by_state,
        "imputed_unknown": by_unknown,
    }


def _detect_and_cap_outliers_iqr(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, dict]:
    """
    Detect outliers using the IQR rule (1.5 * IQR) and add indicator + capped columns.

    Original values are preserved so aggregate financial sums remain exact, while
    outlier flags and Winsorized (`*_capped`) columns support robust modeling.
    """
    df = df.copy()
    outlier_stats = {}

    for col in columns:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        is_outlier = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = int(is_outlier.sum())
        outlier_pct = round(float(is_outlier.mean() * 100), 2)

        flag_col = f"is_{col.lower()}_outlier"
        capped_col = f"{col.lower()}_capped"

        df[flag_col] = is_outlier
        df[capped_col] = df[col].clip(lower=lower_bound, upper=upper_bound).round(4)

        outlier_stats[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower_bound, 4),
            "upper_bound": round(upper_bound, 4),
            "outlier_count": outlier_count,
            "outlier_pct": outlier_pct,
            "raw_min": round(float(df[col].min()), 4),
            "raw_max": round(float(df[col].max()), 4),
            "capped_min": round(float(df[capped_col].min()), 4),
            "capped_max": round(float(df[capped_col].max()), 4),
        }

    return df, outlier_stats


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Execute all data cleaning steps on the raw DataFrame.

    Returns the cleaned DataFrame, extracted returned-order IDs, and cleaning metrics.
    """
    print_section("2. DATA CLEANING")
    df = raw_df.copy()

    # 2a. Identify and separate embedded auxiliary tables (Returns & People blocks)
    # In this raw CSV, non-order rows lack Order Date / Sales and pollute Row ID with text.
    non_order_mask = df["Order Date"].isna()
    non_order_df = df[non_order_mask].copy()

    # Extract valuable business signal (returned Order IDs) before removing non-order rows
    returned_rows = non_order_df[non_order_df["Row ID"].astype(str).str.strip() == "Yes"]
    returned_order_ids = set(returned_rows["Order ID"].dropna().astype(str).str.strip())

    # Isolate valid order records
    orders_df = df[~non_order_mask].copy()
    non_order_rows_removed = int(non_order_mask.sum())
    print(
        f"[Step 2.1] Separated & removed {non_order_rows_removed:,} embedded non-order rows "
        f"(People/Returns blocks); extracted {len(returned_order_ids):,} unique returned Order IDs."
    )

    # 2b. Clean whitespace and normalize text formatting across string columns
    orders_df, text_cells_cleaned = _clean_text_columns(orders_df)
    print(f"[Step 2.2] Normalized whitespace across text columns ({text_cells_cleaned:,} cells updated).")

    # Audit Product ID -> Product Name consistency for transparency
    sku_multi_name_count = int((orders_df.groupby("Product ID")["Product Name"].nunique() > 1).sum())
    name_multi_sku_count = int((orders_df.groupby("Product Name")["Product ID"].nunique() > 1).sum())
    print(
        f"[Step 2.2b] Catalog consistency check: {sku_multi_name_count} Product IDs share >1 name; "
        f"{name_multi_sku_count} Product Names map to >1 Product ID."
    )

    # 2c. Remove duplicate order line-items (excluding surrogate Row ID)
    business_cols = [col for col in orders_df.columns if col != "Row ID"]
    dup_order_mask = orders_df.duplicated(subset=business_cols, keep="first")
    duplicate_orders_removed = int(dup_order_mask.sum())
    orders_df = orders_df[~dup_order_mask].copy()
    print(
        f"[Step 2.3] Removed {duplicate_orders_removed:,} duplicate order line-item(s) "
        f"(matched across all business attributes excluding Row ID)."
    )

    # 2d. Correct incorrect data types
    orders_df["Row ID"] = orders_df["Row ID"].astype("int64")
    orders_df["Order Date"] = pd.to_datetime(orders_df["Order Date"], format="%m/%d/%Y")
    orders_df["Ship Date"] = pd.to_datetime(orders_df["Ship Date"], format="%m/%d/%Y")
    orders_df["Quantity"] = orders_df["Quantity"].astype("int64")
    orders_df["Sales"] = orders_df["Sales"].astype("float64")
    orders_df["Discount"] = orders_df["Discount"].astype("float64")
    orders_df["Profit"] = orders_df["Profit"].astype("float64")

    orders_df["Postal Code"], padded_zip_count = _format_postal_code(orders_df["Postal Code"])
    print(
        "[Step 2.4] Corrected data types: Order/Ship Date -> datetime64, Quantity -> int64, "
        f"Postal Code -> 5-char string ({padded_zip_count:,} East Coast ZIP codes zero-padded)."
    )

    # 2e. Handle missing values in Postal Code via hierarchical imputation
    orders_df, postal_impute_stats = _impute_postal_codes(orders_df)
    orders_df["Postal Code"] = orders_df["Postal Code"].astype("str")
    print(
        f"[Step 2.5] Handled {postal_impute_stats['initial_missing']:,} missing Postal Code values "
        f"(City/State mode: {postal_impute_stats['imputed_by_city_state']}, "
        f"State mode: {postal_impute_stats['imputed_by_state']}, "
        f"Fallback 'Unknown': {postal_impute_stats['imputed_unknown']})."
    )

    # 2f. Detect and handle outliers in Sales and Profit using IQR
    orders_df, outlier_stats = _detect_and_cap_outliers_iqr(orders_df, ["Sales", "Profit"])
    for col, stats in outlier_stats.items():
        print(
            f"[Step 2.6] Outlier handling ({col}): detected {stats['outlier_count']:,} IQR outliers "
            f"({stats['outlier_pct']}%), bounds [{stats['lower_bound']:.2f}, {stats['upper_bound']:.2f}]; "
            f"added flag & Winsorized column."
        )

    cleaning_metrics = {
        "non_order_rows_removed": non_order_rows_removed,
        "returned_orders_extracted": len(returned_order_ids),
        "returned_order_ids": returned_order_ids,
        "text_cells_cleaned": text_cells_cleaned,
        "sku_multi_name_count": sku_multi_name_count,
        "name_multi_sku_count": name_multi_sku_count,
        "duplicate_orders_removed": duplicate_orders_removed,
        "padded_zip_count": padded_zip_count,
        "postal_impute_stats": postal_impute_stats,
        "outlier_stats": outlier_stats,
    }
    return orders_df, cleaning_metrics


# ---------------------------------------------------------------------------
# Stage 3: Data Preprocessing & Validation
# ---------------------------------------------------------------------------
def _to_snake_case(name: str) -> str:
    """Convert column header to clean lowercase snake_case."""
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip())
    return cleaned.strip("_").lower()


def preprocess_dataset(df: pd.DataFrame, returned_order_ids: set[str]) -> tuple[pd.DataFrame, dict]:
    """
    Standardize column names, drop unnecessary columns, engineer analytical features,
    and sort records for downstream analysis.
    """
    print_section("3. DATA PREPROCESSING & VALIDATION")
    df = df.copy()

    # 3a. Standardize column names to snake_case
    rename_map = {col: _to_snake_case(col) for col in df.columns}
    df = df.rename(columns=rename_map)
    print(f"[Step 3.1] Standardized {len(rename_map)} column names to lowercase snake_case.")

    # 3b. Remove unnecessary columns:
    # - 'row_id' is a sequential surrogate index
    # - single-value constant columns (e.g., 'country' == 'United States' for 100% of rows)
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    cols_to_drop = []
    if "row_id" in df.columns:
        cols_to_drop.append("row_id")
    for col in constant_cols:
        if col not in cols_to_drop:
            cols_to_drop.append(col)

    df = df.drop(columns=cols_to_drop)
    print(f"[Step 3.2] Removed unnecessary/zero-variance columns: {cols_to_drop}")

    # 3c. Engineer analysis-ready features
    df["is_returned"] = df["order_id"].isin(returned_order_ids)
    df["shipping_days"] = (df["ship_date"] - df["order_date"]).dt.days.astype("int64")
    df["order_year"] = df["order_date"].dt.year.astype("int64")
    df["order_month"] = df["order_date"].dt.month.astype("int64")
    df["profit_margin"] = np.where(df["sales"] != 0, (df["profit"] / df["sales"]).round(4), 0.0)

    # Sort chronologically by order_date and order_id
    df = df.sort_values(by=["order_date", "order_id", "product_id"]).reset_index(drop=True)
    print(
        "[Step 3.3] Engineered analytical features: "
        "['is_returned', 'shipping_days', 'order_year', 'order_month', 'profit_margin']."
    )

    preprocess_metrics = {
        "dropped_columns": cols_to_drop,
        "engineered_columns": [
            "is_returned",
            "shipping_days",
            "order_year",
            "order_month",
            "profit_margin",
        ],
        "final_rows": int(df.shape[0]),
        "final_cols": int(df.shape[1]),
        "final_columns": list(df.columns),
        "final_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "returned_line_items_count": int(df["is_returned"].sum()),
    }
    return df, preprocess_metrics


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate data integrity, schema, completeness, and domain rules on the final dataset.

    Raises ValueError if any validation assertion fails.
    """
    checks = {
        "zero_missing_values": int(df.isna().sum().sum()) == 0,
        "zero_exact_duplicates": int(df.duplicated().sum()) == 0,
        "order_date_is_datetime": bool(pd.api.types.is_datetime64_any_dtype(df["order_date"])),
        "ship_date_is_datetime": bool(pd.api.types.is_datetime64_any_dtype(df["ship_date"])),
        "quantity_is_integer": bool(pd.api.types.is_integer_dtype(df["quantity"])),
        "sales_positive": bool((df["sales"] > 0).all()),
        "quantity_positive": bool((df["quantity"] >= 1).all()),
        "discount_in_range": bool(((df["discount"] >= 0.0) & (df["discount"] <= 1.0)).all()),
        "shipping_days_non_negative": bool((df["shipping_days"] >= 0).all()),
        "postal_code_valid_format": bool(
            df["postal_code"].str.match(r"^(\d{5}|Unknown)$").all()
        ),
    }

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Dataset validation failed on checks: {failed}")

    print("[Step 3.4] Validation passed: all 10 automated data quality assertions succeeded.")
    print(f"\nCleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("Cleaned dataset first 5 rows:")
    with pd.option_context("display.max_columns", 10, "display.width", 120):
        print(df.head(5))

    return {
        "checks": checks,
        "passed_count": len(checks),
        "total_checks": len(checks),
        "clean_missing_total": int(df.isna().sum().sum()),
        "clean_duplicates_total": int(df.duplicated().sum()),
        "clean_memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 3),
    }


# ---------------------------------------------------------------------------
# Stage 4: Visualizations & Export
# ---------------------------------------------------------------------------
def generate_visualizations(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    raw_metrics: dict,
    clean_metrics: dict,
    output_dir: Path,
) -> list[Path]:
    """Generate before-and-after data quality visualizations using Matplotlib & Seaborn."""
    print_section("4. GENERATING VISUALIZATIONS & EXPORTING OUTPUTS")
    sns.set_theme(style="whitegrid", context="notebook")
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # --- Visualization 1: Missing Values Before vs After Cleaning ---
    raw_missing = pd.Series(raw_metrics["raw_missing_by_col"]).sort_values(ascending=True)
    # Show columns that had missing values in raw data compared to 0 after cleaning
    missing_cols = raw_missing[raw_missing > 0]
    fig, ax = plt.subplots(figsize=(11, 7))
    y_pos = np.arange(len(missing_cols))
    bars_before = ax.barh(
        y_pos + 0.18,
        missing_cols.values,
        height=0.35,
        color="#E74C3C",
        label=f"Before Cleaning (Total: {raw_metrics['raw_missing_total']:,} nulls)",
    )
    ax.barh(
        y_pos - 0.18,
        np.zeros(len(missing_cols)),
        height=0.35,
        color="#2ECC71",
        label=f"After Cleaning (Total: {int(clean_df.isna().sum().sum())} nulls)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(missing_cols.index)
    ax.set_xlabel("Missing Value Count")
    ax.set_title("Missing Values per Column: Before vs. After Cleaning", fontweight="bold", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

    for bar in bars_before:
        width = bar.get_width()
        ax.text(width + 12, bar.get_y() + bar.get_height() / 2, f"{int(width):,}", va="center", fontsize=8.5)

    ax.set_xlim(0, missing_cols.max() * 1.15)
    plt.tight_layout()
    chart_1 = output_dir / "missing_values_comparison.png"
    fig.savefig(chart_1, dpi=200)
    plt.close(fig)
    saved_paths.append(chart_1)

    # --- Visualization 2: Data Quality & Record Resolution Overview ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left panel: Record lifecycle from raw to clean
    stages = [
        "Raw CSV\nRecords",
        "Non-Order Rows\nRemoved",
        "Duplicate Orders\nRemoved",
        "Final Clean\nRecords",
    ]
    counts = [
        raw_metrics["raw_rows"],
        clean_metrics["non_order_rows_removed"],
        clean_metrics["duplicate_orders_removed"],
        len(clean_df),
    ]
    colors = ["#3498DB", "#E67E22", "#E74C3C", "#2ECC71"]
    bars = axes[0].bar(stages, counts, color=colors, width=0.58)
    axes[0].set_title("Record Audit: Raw Input to Validated Dataset", fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Rows")
    axes[0].set_ylim(0, max(counts) * 1.15)
    for bar in bars:
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            height + max(counts) * 0.02,
            f"{int(height):,}",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )

    # Right panel: Quality KPIs Before vs After (%)
    raw_cells = raw_df.shape[0] * raw_df.shape[1]
    raw_completeness = (1 - raw_metrics["raw_missing_total"] / raw_cells) * 100
    raw_uniqueness = (1 - raw_metrics["raw_exact_duplicates"] / raw_df.shape[0]) * 100
    raw_order_validity = (1 - clean_metrics["non_order_rows_removed"] / raw_df.shape[0]) * 100

    clean_cells = clean_df.shape[0] * clean_df.shape[1]
    clean_completeness = (1 - int(clean_df.isna().sum().sum()) / clean_cells) * 100
    clean_uniqueness = (1 - int(clean_df.duplicated().sum()) / len(clean_df)) * 100
    clean_order_validity = 100.0

    kpis = ["Completeness\n(Non-Null Cells)", "Row Uniqueness\n(Non-Duplicate)", "Schema Validity\n(Valid Orders)"]
    before_vals = [raw_completeness, raw_uniqueness, raw_order_validity]
    after_vals = [clean_completeness, clean_uniqueness, clean_order_validity]

    x = np.arange(len(kpis))
    width = 0.34
    b1 = axes[1].bar(x - width / 2, before_vals, width, label="Before Cleaning", color="#E74C3C")
    b2 = axes[1].bar(x + width / 2, after_vals, width, label="After Cleaning", color="#2ECC71")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(kpis)
    axes[1].set_ylim(80, 104)
    axes[1].set_ylabel("Quality Score (%)")
    axes[1].set_title("Data Quality Metrics: Before vs. After (%)", fontweight="bold", pad=12)
    axes[1].legend(loc="lower right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    chart_2 = output_dir / "data_quality_summary.png"
    fig.savefig(chart_2, dpi=200)
    plt.close(fig)
    saved_paths.append(chart_2)

    # --- Visualization 3: Outliers Before vs After IQR Capping ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    sales_stats = clean_metrics["outlier_stats"]["Sales"]
    profit_stats = clean_metrics["outlier_stats"]["Profit"]

    sns.boxplot(x=clean_df["sales"], ax=axes[0, 0], color="#E74C3C")
    axes[0, 0].set_title(
        f"Sales (Raw) — {sales_stats['outlier_count']:,} Outliers ({sales_stats['outlier_pct']}%)",
        fontweight="bold",
    )
    axes[0, 0].set_xlabel("Sales ($)")

    sns.boxplot(x=clean_df["sales_capped"], ax=axes[0, 1], color="#2ECC71")
    axes[0, 1].set_title(
        f"Sales (IQR Capped <= {sales_stats['upper_bound']:.2f})",
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("Sales Capped ($)")

    sns.boxplot(x=clean_df["profit"], ax=axes[1, 0], color="#E74C3C")
    axes[1, 0].set_title(
        f"Profit (Raw) — {profit_stats['outlier_count']:,} Outliers ({profit_stats['outlier_pct']}%)",
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("Profit ($)")

    sns.boxplot(x=clean_df["profit_capped"], ax=axes[1, 1], color="#2ECC71")
    axes[1, 1].set_title(
        f"Profit (IQR Capped [{profit_stats['lower_bound']:.2f}, {profit_stats['upper_bound']:.2f}])",
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("Profit Capped ($)")

    fig.suptitle("Numeric Outlier Handling (IQR Method): Raw vs. Winsorized Distributions", fontweight="bold", y=1.01)
    plt.tight_layout()
    chart_3 = output_dir / "outlier_handling_comparison.png"
    fig.savefig(chart_3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart_3)

    for path in saved_paths:
        print(f"[Chart Saved] {path.relative_to(PROJECT_ROOT)}")

    return saved_paths


def save_outputs(
    clean_df: pd.DataFrame,
    raw_metrics: dict,
    clean_metrics: dict,
    preprocess_metrics: dict,
    validation_results: dict,
    chart_paths: list[Path],
    cleaned_path: Path,
    report_path: Path,
) -> None:
    """Export the cleaned CSV dataset and dynamically generated cleaning report."""
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(cleaned_path, index=False)
    print(f"[CSV Saved]   {cleaned_path.relative_to(PROJECT_ROOT)}")

    sales_out = clean_metrics["outlier_stats"]["Sales"]
    profit_out = clean_metrics["outlier_stats"]["Profit"]
    post_imp = clean_metrics["postal_impute_stats"]
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "==============================================================================",
        "CODSOFT DATA ANALYTICS INTERNSHIP - TASK 1: DATA CLEANING & PREPROCESSING",
        "AUTOMATED DATA CLEANING REPORT",
        "==============================================================================",
        f"Generated At       : {generated_at}",
        f"Source Dataset     : {RAW_DATA_PATH.relative_to(PROJECT_ROOT)}",
        f"Cleaned Dataset    : {cleaned_path.relative_to(PROJECT_ROOT)}",
        "",
        "1. RAW DATASET SUMMARY",
        "------------------------------------------------------------------------------",
        f"Raw Shape          : {raw_metrics['raw_rows']:,} rows x {raw_metrics['raw_cols']} columns",
        f"Memory Usage (Raw) : {raw_metrics['raw_memory_mb']} MB",
        f"Missing Cells      : {raw_metrics['raw_missing_total']:,}",
        f"Exact Duplicates   : {raw_metrics['raw_exact_duplicates']:,}",
        f"Non-Numeric Row IDs: {raw_metrics['raw_non_numeric_row_ids']:,} (embedded People/Returns tables)",
        "",
        "Missing Values by Column (Raw):",
    ]

    for col, count in raw_metrics["raw_missing_by_col"].items():
        if count > 0:
            pct = (count / raw_metrics["raw_rows"]) * 100
            lines.append(f"  - {col:<16}: {count:>5,} ({pct:.2f}%)")

    lines.extend([
        "",
        "2. DATA CLEANING ACTIONS PERFORMED",
        "------------------------------------------------------------------------------",
        f"Non-Order Rows Removed     : {clean_metrics['non_order_rows_removed']:,} "
        "(embedded People & Returns blocks)",
        f"Returned Orders Extracted  : {clean_metrics['returned_orders_extracted']:,} unique Order IDs "
        f"({preprocess_metrics['returned_line_items_count']:,} order line items flagged)",
        f"Duplicate Orders Removed   : {clean_metrics['duplicate_orders_removed']:,} "
        "(matched across all business attributes excluding Row ID)",
        f"Text Cells Normalized      : {clean_metrics['text_cells_cleaned']:,}",
        f"Postal Codes Zero-Padded   : {clean_metrics['padded_zip_count']:,} (restored leading zeros)",
        "Postal Code Imputation     :",
        f"  - Initial missing        : {post_imp['initial_missing']:,}",
        f"  - Imputed via City/State : {post_imp['imputed_by_city_state']:,}",
        f"  - Imputed via State      : {post_imp['imputed_by_state']:,}",
        f"  - Fallback ('Unknown')   : {post_imp['imputed_unknown']:,}",
        "Catalog Audit (Read-Only)  :",
        f"  - Product IDs w/ >1 Name : {clean_metrics['sku_multi_name_count']:,}",
        f"  - Product Names w/ >1 ID : {clean_metrics['name_multi_sku_count']:,}",
        "",
        "Data Type Corrections:",
        "  - Order Date / Ship Date : str -> datetime64",
        "  - Quantity               : float64 -> int64",
        "  - Postal Code            : float64 -> str (5-digit zero-padded ZIP / 'Unknown')",
        "  - Sales/Discount/Profit  : float64 verified",
        "",
        "Outlier Detection & Handling (IQR 1.5x Method):",
        f"  - Sales  : {sales_out['outlier_count']:,} outliers ({sales_out['outlier_pct']}%) | "
        f"IQR bounds [{sales_out['lower_bound']:.2f}, {sales_out['upper_bound']:.2f}] | "
        f"Raw max: {sales_out['raw_max']:.2f} -> Capped max: {sales_out['capped_max']:.2f}",
        f"  - Profit : {profit_out['outlier_count']:,} outliers ({profit_out['outlier_pct']}%) | "
        f"IQR bounds [{profit_out['lower_bound']:.2f}, {profit_out['upper_bound']:.2f}] | "
        f"Raw range: [{profit_out['raw_min']:.2f}, {profit_out['raw_max']:.2f}] -> "
        f"Capped range: [{profit_out['capped_min']:.2f}, {profit_out['capped_max']:.2f}]",
        "",
        "3. DATA PREPROCESSING & FEATURE ENGINEERING",
        "------------------------------------------------------------------------------",
        "Column Names Standardized  : Converted all headers to lowercase snake_case",
        f"Unnecessary Cols Dropped   : {', '.join(preprocess_metrics['dropped_columns'])}",
        f"Engineered Columns Added   : {', '.join(preprocess_metrics['engineered_columns'])}, "
        "is_sales_outlier, sales_capped, is_profit_outlier, profit_capped",
        "",
        "4. CLEANED DATASET SUMMARY & VALIDATION",
        "------------------------------------------------------------------------------",
        f"Cleaned Shape      : {preprocess_metrics['final_rows']:,} rows x "
        f"{preprocess_metrics['final_cols']} columns",
        f"Memory Usage       : {validation_results['clean_memory_mb']} MB",
        f"Missing Cells      : {validation_results['clean_missing_total']:,}",
        f"Duplicate Rows     : {validation_results['clean_duplicates_total']:,}",
        f"Validation Checks  : {validation_results['passed_count']}/"
        f"{validation_results['total_checks']} PASSED",
        "",
        "Final Column Schema:",
    ])

    for col, dtype in preprocess_metrics["final_dtypes"].items():
        lines.append(f"  - {col:<20}: {dtype}")

    lines.extend([
        "",
        "Validation Assertions:",
    ])
    for check_name, passed in validation_results["checks"].items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"  - [{status}] {check_name}")

    lines.extend([
        "",
        "5. KEY BUSINESS & ANALYTICAL SUMMARY (CLEANED DATA)",
        "------------------------------------------------------------------------------",
        f"Date Range         : {clean_df['order_date'].min().date()} to "
        f"{clean_df['order_date'].max().date()}",
        f"Unique Orders      : {clean_df['order_id'].nunique():,}",
        f"Unique Customers   : {clean_df['customer_id'].nunique():,}",
        f"Total Sales (Raw)  : ${clean_df['sales'].sum():,.2f}",
        f"Total Profit (Raw) : ${clean_df['profit'].sum():,.2f}",
        f"Avg Shipping Days  : {clean_df['shipping_days'].mean():.2f} days",
        f"Return Rate (Lines): {clean_df['is_returned'].mean() * 100:.2f}%",
        "",
        "Generated Visualizations:",
    ])
    for chart in chart_paths:
        lines.append(f"  - {chart.relative_to(PROJECT_ROOT)}")

    lines.append("==============================================================================")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Report Saved] {report_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    """Orchestrate the complete data cleaning and preprocessing workflow."""
    warnings.filterwarnings("ignore", category=FutureWarning)

    raw_df = load_dataset(RAW_DATA_PATH)
    raw_metrics = inspect_dataset(raw_df)

    cleaned_orders_df, clean_metrics = clean_dataset(raw_df)
    preprocessed_df, preprocess_metrics = preprocess_dataset(
        cleaned_orders_df, clean_metrics["returned_order_ids"]
    )
    validation_results = validate_dataset(preprocessed_df)

    chart_paths = generate_visualizations(
        raw_df=raw_df,
        clean_df=preprocessed_df,
        raw_metrics=raw_metrics,
        clean_metrics=clean_metrics,
        output_dir=OUTPUT_DIR,
    )

    save_outputs(
        clean_df=preprocessed_df,
        raw_metrics=raw_metrics,
        clean_metrics=clean_metrics,
        preprocess_metrics=preprocess_metrics,
        validation_results=validation_results,
        chart_paths=chart_paths,
        cleaned_path=CLEANED_DATA_PATH,
        report_path=REPORT_PATH,
    )

    print_section("PIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
