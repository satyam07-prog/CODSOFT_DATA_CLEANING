# Data Cleaning & Preprocessing — CODSOFT Data Analytics Internship (Task 1)

A complete, reproducible Python data cleaning and preprocessing pipeline built for **Task 1** of the **CODSOFT Data Analytics Internship**. The project transforms a raw, multi-table contaminated **Sample Superstore** retail dataset into a validated, analysis-ready dataset alongside an automated audit report and before/after data quality visualizations.

---

## Project Objective

Perform end-to-end data cleaning, preprocessing, validation, and visual quality reporting on a real-world CSV dataset using **Python**, **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn**.

---

## Project Structure

```text
CODSOFT_DATA_CLEANING/
│
├── dataset/
│   └── raw_dataset.csv                     # Raw Sample Superstore dataset (10,800 x 21)
│
├── output/
│   ├── cleaned_dataset.csv                 # Validated, analysis-ready dataset (9,993 x 28)
│   ├── cleaning_report.txt                 # Dynamically generated cleaning & validation summary
│   ├── missing_values_comparison.png       # Missing values per column (Before vs. After)
│   ├── data_quality_summary.png            # Record audit & data quality KPI comparison
│   └── outlier_handling_comparison.png     # IQR outlier capping comparison (Sales & Profit)
│
├── src/
│   └── data_cleaning.py                    # Modular cleaning, preprocessing & plotting pipeline
│
├── README.md
└── requirements.txt
```

---

## Key Data Quality Issues Found & Fixed

Running `src/data_cleaning.py` on `dataset/raw_dataset.csv` automatically detects and resolves the following real-world issues:

1. **Embedded Auxiliary Tables (806 Non-Order Rows):**
   - The raw CSV contains appended **People** (regional managers) and **Returns** (`Returned` / `Order ID`) blocks mixed into the `Orders` table, leaving 19 columns null and polluting `Row ID` with text values.
   - **Fix:** Extracted **296 unique returned `Order ID`s** (flagging **800** order line items via `is_returned`) before cleanly separating and removing the 806 non-order rows.

2. **Duplicate Records:**
   - **504** exact row duplicates existed in the raw file (primarily repeated Order IDs in the Returns block), plus **1** duplicate order line item (`US-2015-150119`) across business attributes excluding `Row ID`.
   - **Fix:** Deduplicated on all business attributes (`keep='first'`), leaving **0** duplicates.

3. **Missing / Null Values (15,325 Raw Null Cells -> 0):**
   - After removing the 806 non-order rows, **11** order records in Burlington, Vermont still lacked `Postal Code`.
   - **Fix:** Implemented hierarchical imputation (`(City, State)` mode -> `State` mode -> `"Unknown"` fallback), eliminating 100% of missing values.

4. **Incorrect Data Types & Formatting:**
   - `Order Date` and `Ship Date` were stored as strings (`str`) -> converted to `datetime64`.
   - `Quantity` was stored as `float64` -> converted to `int64`.
   - `Postal Code` was stored as `float64` -> converted to zero-padded 5-digit strings (restoring leading zeros on **438** East Coast ZIP codes).
   - Normalized extra whitespace across **257** text cells.

5. **Outlier Detection & Handling (IQR 1.5x Method):**
   - Detected **1,167** `Sales` outliers (`11.68%`) and **1,881** `Profit` outliers (`18.82%`).
   - **Fix:** Preserved original `sales` and `profit` columns for exact revenue/profit totals while adding boolean outlier flags (`is_sales_outlier`, `is_profit_outlier`) and Winsorized/IQR-capped columns (`sales_capped`, `profit_capped`).

6. **Preprocessing, Feature Engineering & Validation:**
   - Standardized all column names to lowercase `snake_case`.
   - Removed unnecessary/zero-variance columns (`row_id`, `country`).
   - Added analytical features: `is_returned`, `shipping_days`, `order_year`, `order_month`, `profit_margin`.
   - Verified final integrity with **10/10 automated validation assertions**.

---

## Visualizations

| Missing Values (Before vs. After) | Data Quality Summary | Outlier Handling (IQR) |
| :---: | :---: | :---: |
| ![Missing Values](output/missing_values_comparison.png) | ![Quality Summary](output/data_quality_summary.png) | ![Outlier Comparison](output/outlier_handling_comparison.png) |

---

## Installation & Execution

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd CODSOFT_DATA_CLEANING
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Cleaning & Preprocessing Pipeline
```bash
python src/data_cleaning.py
```

---

## Output Artifacts

After execution, inspect the `output/` directory:
- `output/cleaned_dataset.csv` — Final cleaned & preprocessed dataset (`9,993 rows x 28 columns`, `0` nulls, `0` duplicates).
- `output/cleaning_report.txt` — Dynamically generated audit report summarizing raw metrics, transformations, schema, and validation results.
- `output/*.png` — Visual comparisons of missing values, quality scores, and outlier distributions before vs. after cleaning.

---

## Tech Stack

- **Python 3.12+**
- **Pandas** — Data loading, transformation, deduplication, and type casting
- **NumPy** — Numerical operations and conditional feature engineering
- **Matplotlib & Seaborn** — Data quality and outlier distribution visualizations
