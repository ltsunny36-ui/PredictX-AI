
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Create output folders
os.makedirs("analysis/charts", exist_ok=True)

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target = "Machine failure"

# 1. Dataset overview
print("\n===== DATASET OVERVIEW =====")
print("Rows and columns:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate records:", df.duplicated().sum())

for col in ["UDI", "Product ID"]:
    if col in df.columns:
        print(f"{col} unique values:", df[col].nunique())

# 2. Machine type distribution
print("\n===== MACHINE TYPE DISTRIBUTION =====")
print(df["Type"].value_counts())

# 3. Numeric feature statistics
print("\n===== FEATURE STATISTICS =====")
print(df[features].describe().round(2))

# 4. Failure analysis
print("\n===== MACHINE FAILURE ANALYSIS =====")
failure_counts = df[target].value_counts().sort_index()
print("Normal machines:", failure_counts.get(0, 0))
print("Failed machines:", failure_counts.get(1, 0))
print("Failure percentage:", round(df[target].mean() * 100, 2), "%")

print("\nFailure rate by machine type (%):")
print((df.groupby("Type")[target].mean() * 100).round(2))

print("\n===== NORMAL VS FAILED MACHINES =====")
print(df.groupby(target)[features].agg(["mean", "median"]).round(2))

# 5. Failure mode analysis
failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
available_modes = [c for c in failure_modes if c in df.columns]

print("\n===== FAILURE MODE COUNTS =====")
if available_modes:
    print(df[available_modes].sum())
else:
    print("No failure mode columns found.")

# Chart 1: Failure distribution
failure_counts.plot(kind="bar", rot=0)
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0=Normal, 1=Failed)")
plt.ylabel("Number of Machines")
plt.tight_layout()
plt.savefig("analysis/charts/01_failure_distribution.png")
plt.close()

# Chart 2: Failure rate by Type
(df.groupby("Type")[target].mean() * 100).plot(
    kind="bar", rot=0
)
plt.title("Failure Rate by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate (%)")
plt.tight_layout()
plt.savefig("analysis/charts/02_failure_rate_by_type.png")
plt.close()

# Chart 3: Feature histograms
df[features].hist(figsize=(12, 9), bins=30)
plt.suptitle("Sensor Feature Distributions")
plt.tight_layout()
plt.savefig("analysis/charts/03_feature_histograms.png")
plt.close()

# Chart 4: Healthy vs Failed boxplots
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for feature, ax in zip(features, axes.flatten()):
    df.boxplot(column=feature, by=target, ax=ax)
    ax.set_title(feature)
    ax.set_xlabel("Machine Failure (0=Normal, 1=Failed)")
plt.suptitle("Healthy vs Failed Machine Comparison")
plt.tight_layout()
plt.savefig("analysis/charts/04_healthy_vs_failed_boxplots.png")
plt.close()

# Chart 5: Correlation heatmap
corr = df[features + [target]].corr()
plt.figure(figsize=(10, 7))
plt.imshow(corr, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("analysis/charts/05_correlation_heatmap.png")
plt.close()

# 6. Generate summary report
with open("analysis/analysis_summary.md", "w") as f:
    f.write("# PredictX-AI: Data Analysis Report\n\n")
    f.write("## Dataset Overview\n\n")
    f.write(f"- Total records: {len(df)}\n")
    f.write(f"- Total columns: {len(df.columns)}\n")
    f.write(f"- Missing values: {int(df.isnull().sum().sum())}\n")
    f.write(f"- Duplicate records: {int(df.duplicated().sum())}\n\n")

    f.write("## Machine Failure Distribution\n\n")
    f.write(f"- Normal machines: {failure_counts.get(0, 0)}\n")
    f.write(f"- Failed machines: {failure_counts.get(1, 0)}\n")
    f.write(f"- Failure percentage: {df[target].mean()*100:.2f}%\n\n")

    f.write("## Machine Type Distribution\n\n")
    f.write(df["Type"].value_counts().to_markdown())
    f.write("\n\n## Failure Rate by Type\n\n")
    f.write((df.groupby("Type")[target].mean()*100).round(2).to_markdown())
    f.write("\n\n## Numeric Feature Statistics\n\n")
    f.write(df[features].describe().round(2).to_markdown())
    f.write("\n\n## Failure Mode Counts\n\n")
    if available_modes:
        f.write(df[available_modes].sum().to_frame("Count").to_markdown())
    else:
        f.write("No failure mode columns available.")
    f.write("\n\n## Charts\n\n")
    for i, name in enumerate([
        "01_failure_distribution.png",
        "02_failure_rate_by_type.png",
        "03_feature_histograms.png",
        "04_healthy_vs_failed_boxplots.png",
        "05_correlation_heatmap.png"
    ], 1):
        f.write(f"![Chart {i}](charts/{name})\n\n")

print("\n===== ANALYSIS COMPLETED =====")
print("Report: analysis/analysis_summary.md")
print("Charts:", os.listdir("analysis/charts"))
