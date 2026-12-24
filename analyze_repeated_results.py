
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results_repeated")
CHARTS_DIR = Path("charts_final")

CHARTS_DIR.mkdir(exist_ok=True)

input_file = RESULTS_DIR / "all_trials.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Missing results_repeated/all_trials.csv. "
        "Complete Step 15 first."
    )

# Read repeated benchmark results.
df = pd.read_csv(input_file)

metrics = [
    "insertion_seconds",
    "avg_search_ms",
    "p95_search_ms"
]

# Validate the expected experimental coverage.
expected_databases = {
    "Qdrant",
    "MongoDB",
    "PostgreSQL pgvector"
}
expected_sizes = {1000, 5000, 10000}
expected_trials = {1, 2, 3, 4, 5}

if set(df["database"]) != expected_databases:
    raise ValueError(
        "Database names or results are incomplete."
    )

if set(df["dataset_size"]) != expected_sizes:
    raise ValueError(
        "Dataset sizes are incomplete."
    )

for (database, size), group in df.groupby(
    ["database", "dataset_size"]
):
    if set(group["trial"]) != expected_trials:
        raise ValueError(
            f"Incomplete trials for {database}, {size}"
        )

# Calculate mean and sample standard deviation.
summary = df.groupby(
    ["database", "dataset_size"],
    as_index=False
)[metrics].agg(["mean", "std"])

# Flatten column names.
summary.columns = [
    "_".join(col).strip("_")
    if isinstance(col, tuple) else col
    for col in summary.columns
]

summary = summary.sort_values(
    ["dataset_size", "database"]
)

output = RESULTS_DIR / "summary_statistics.csv"
summary.to_csv(output, index=False)

print("\nSummary statistics:")
print(summary.to_string(index=False))

print(f"\nSaved summary: {output}")


def plot_metric(metric, title, ylabel, filename):
    plt.figure(figsize=(9, 5))

    for database, group in df.groupby("database"):
        stats = (
            group.groupby("dataset_size")[metric]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("dataset_size")
        )

        plt.errorbar(
            stats["dataset_size"],
            stats["mean"],
            yerr=stats["std"],
            marker="o",
            capsize=4,
            label=database
        )

    plt.title(title)
    plt.xlabel("Dataset Size (Number of Vectors)")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    chart_path = CHARTS_DIR / filename
    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"Saved chart: {chart_path}")


plot_metric(
    "insertion_seconds",
    "Mean Vector Insertion Time (5 Trials)",
    "Insertion Time (seconds)",
    "insertion_mean_std.png"
)

plot_metric(
    "avg_search_ms",
    "Mean Search Latency (5 Trials)",
    "Average Search Latency (ms)",
    "search_latency_mean_std.png"
)

plot_metric(
    "p95_search_ms",
    "P95 Search Latency (5 Trials)",
    "P95 Search Latency (ms)",
    "p95_latency_mean_std.png"
)

print("\nAnalysis completed successfully!")
