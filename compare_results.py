
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
CHARTS_DIR = Path("charts")
CHARTS_DIR.mkdir(exist_ok=True)

files = [
    RESULTS_DIR / "qdrant_results.csv",
    RESULTS_DIR / "mongodb_results.csv",
    RESULTS_DIR / "postgresql_results.csv"
]

# Check all benchmark result files exist.
for file in files:
    if not file.exists():
        raise FileNotFoundError(
            f"Missing {file}. Run its benchmark first."
        )

# Combine all three databases' results.
data = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

data = data.sort_values(
    ["dataset_size", "database"]
)

# Save combined results.
combined_path = RESULTS_DIR / "combined_results.csv"
data.to_csv(combined_path, index=False)

print("\nCombined benchmark results:")
print(data.to_string(index=False))


def create_chart(metric, title, ylabel, filename):
    plt.figure(figsize=(9, 5))

    for database, group in data.groupby("database"):
        group = group.sort_values("dataset_size")

        plt.plot(
            group["dataset_size"],
            group[metric],
            marker="o",
            label=database
        )

    plt.title(title)
    plt.xlabel("Dataset Size (Number of Vectors)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = CHARTS_DIR / filename
    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Saved: {output}")


create_chart(
    "insertion_seconds",
    "Vector Insertion Time Comparison",
    "Insertion Time (seconds)",
    "insertion_time.png"
)

create_chart(
    "avg_search_ms",
    "Average Vector Search Latency Comparison",
    "Average Search Latency (ms)",
    "average_search_latency.png"
)

create_chart(
    "p95_search_ms",
    "P95 Vector Search Latency Comparison",
    "P95 Search Latency (ms)",
    "p95_search_latency.png"
)

print("\nAll comparison charts generated successfully!")
