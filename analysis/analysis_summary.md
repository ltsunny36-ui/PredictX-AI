# PredictX-AI — Exploratory Data Analysis Summary

> Generated directly from running `analysis/analysis.py` on `data/ai4i2020.csv`.

## 1. Dataset Overview & Data Quality
- **Rows:** 10,000
- **Columns:** 14
- **Missing Values:** No missing values were found in any column (0 missing entries total).
- **Exact Duplicate Rows:** 0
- `UDI`: 10,000 unique values out of 10,000 rows (All unique).
- `Product ID`: 10,000 unique values out of 10,000 rows (All unique).

### Columns, Data Types & Missing Values
| Column | Data Type | Missing Values |
| :--- | :--- | :--- |
| UDI | int64 | 0 |
| Product ID | object | 0 |
| Type | object | 0 |
| Air temperature [K] | float64 | 0 |
| Process temperature [K] | float64 | 0 |
| Rotational speed [rpm] | int64 | 0 |
| Torque [Nm] | float64 | 0 |
| Tool wear [min] | int64 | 0 |
| Machine failure | int64 | 0 |
| TWF | int64 | 0 |
| HDF | int64 | 0 |
| PWF | int64 | 0 |
| OSF | int64 | 0 |
| RNF | int64 | 0 |

---

## 2. Machine Type Distribution (`L`, `M`, `H`)
| Type | Count | Percentage (%) |
| :--- | :--- | :--- |
| L | 6000 | 60.0 |
| M | 2997 | 29.97 |
| H | 1003 | 10.03 |

---

## 3. Numeric Sensor Feature Distributions
| index | count | mean | std | min | q25 | median | q75 | max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Air temperature [K] | 10000 | 300.005 | 2.0 | 295.3 | 298.3 | 300.1 | 301.5 | 304.5 |
| Process temperature [K] | 10000 | 310.006 | 1.484 | 305.7 | 308.8 | 310.1 | 311.1 | 313.8 |
| Rotational speed [rpm] | 10000 | 1538.776 | 179.284 | 1168.0 | 1423.0 | 1503.0 | 1612.0 | 2886.0 |
| Torque [Nm] | 10000 | 39.987 | 9.969 | 3.8 | 33.2 | 40.1 | 46.8 | 76.6 |
| Tool wear [min] | 10000 | 107.951 | 63.654 | 0.0 | 53.0 | 108.0 | 162.0 | 253.0 |

---

## 4. Machine Failure Analysis
- **Normal Machines (`Machine failure = 0`):** 9,661 (96.61%)
- **Failed Machines (`Machine failure = 1`):** 339 (3.39%)
- **What this means for beginners:** Machine failures are rare compared to normal operation (an imbalanced dataset), so simple overall accuracy alone can be misleading when evaluating a model.

### Failure Rate by Machine Type
| Type | total | failures | failure_rate_pct |
| :--- | :--- | :--- | :--- |
| L | 6000 | 235 | 3.92 |
| M | 2997 | 83 | 2.77 |
| H | 1003 | 21 | 2.09 |

- Highest observed failure rate by Type: **`L`** at **3.92%** (235 failures out of 6,000 records).

### Operating Conditions: Normal vs. Failed Machines
| index | Normal Mean (0) | Failed Mean (1) | Mean Diff (1 - 0) | Normal Median (0) | Failed Median (1) | Median Diff (1 - 0) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Air temperature [K] | 299.974 | 300.886 | 0.912 | 300.0 | 301.6 | 1.6 |
| Process temperature [K] | 309.996 | 310.29 | 0.295 | 310.0 | 310.4 | 0.4 |
| Rotational speed [rpm] | 1540.26 | 1496.487 | -43.773 | 1507.0 | 1365.0 | -142.0 |
| Torque [Nm] | 39.63 | 50.168 | 10.538 | 39.9 | 53.7 | 13.8 |
| Tool wear [min] | 106.694 | 143.782 | 37.088 | 107.0 | 165.0 | 58.0 |

### Correlation with `Machine failure` (Strongest to Weakest)
- `Torque [Nm]` (correlation `+0.1913`): failed machines tended to show higher values.
- `Tool wear [min]` (correlation `+0.1054`): failed machines tended to show higher values.
- `Air temperature [K]` (correlation `+0.0826`): failed machines tended to show higher values.
- `Rotational speed [rpm]` (correlation `-0.0442`): failed machines tended to show lower values.
- `Process temperature [K]` (correlation `+0.0359`): failed machines tended to show higher values.

---

## 5. Failure-Mode Sub-Columns (Exploratory Context Only)
The raw dataset includes specific failure-mode indicator columns. Per `PROJECT_SPEC.md`, these are **excluded from ML model training** to prevent data leakage, but they are helpful for understanding why failures happened:

| Code | Meaning | Count | % of All Machines | % of Failed Machines |
| :--- | :--- | :--- | :--- | :--- |
| TWF | Tool Wear Failure | 46 | 0.46 | 13.57 |
| HDF | Heat Dissipation Failure | 115 | 1.15 | 33.92 |
| PWF | Power Failure | 95 | 0.95 | 28.02 |
| OSF | Overstrain Failure | 98 | 0.98 | 28.91 |
| RNF | Random Failure | 19 | 0.19 | 5.6 |

---

## 6. Generated Charts (`analysis/charts/`)
- `analysis/charts/01_failure_distribution.png`
- `analysis/charts/02_failure_rate_by_type.png`
- `analysis/charts/03_feature_histograms.png`
- `analysis/charts/04_healthy_vs_failed_boxplots.png`
- `analysis/charts/05_correlation_heatmap.png`

![Failure Distribution](charts/01_failure_distribution.png)
![Failure Rate by Type](charts/02_failure_rate_by_type.png)
![Feature Histograms](charts/03_feature_histograms.png)
![Healthy vs Failed Boxplots](charts/04_healthy_vs_failed_boxplots.png)
![Correlation Heatmap](charts/05_correlation_heatmap.png)
