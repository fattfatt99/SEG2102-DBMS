
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import shutil
import csv
import time

TRIALS = 5

RESULTS_DIR = Path("results")
REPEATED_DIR = Path("results_repeated")
REPEATED_DIR.mkdir(exist_ok=True)

BENCHMARKS = [
    ("Qdrant", "benchmark_qdrant.py", "qdrant_results.csv"),
    ("MongoDB", "benchmark_mongodb.py", "mongodb_results.csv"),
    ("PostgreSQL", "benchmark_postgresql.py", "postgresql_results.csv")
]

all_results = []

for database, script, filename in BENCHMARKS:
    print(f"\n{'=' * 55}")
    print(f"Starting repeated benchmarks: {database}")
    print(f"{'=' * 55}")

    for trial in range(1, TRIALS + 1):
        print(f"\n{database} - Trial {trial}/{TRIALS}", flush=True)

        start = time.perf_counter()

        subprocess.run(
            [sys.executable, script],
            check=True
        )

        duration = time.perf_counter() - start

        source = RESULTS_DIR / filename

        if not source.exists():
            raise FileNotFoundError(
                f"Benchmark did not create {source}"
            )

        # Preserve the individual trial results.
        destination = (
            REPEATED_DIR /
            f"{database.lower()}_trial_{trial}.csv"
        )

        shutil.copy2(source, destination)

        with source.open(newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                row["trial"] = trial
                row["total_script_seconds"] = round(duration, 4)
                all_results.append(row)

        print(f"Saved: {destination}", flush=True)

        # Short pause between trials.
        time.sleep(3)

# Combine all trial measurements.
output = REPEATED_DIR / "all_trials.csv"

with output.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "database",
            "dataset_size",
            "dimensions",
            "insertion_seconds",
            "index_seconds",
            "avg_search_ms",
            "p95_search_ms",
            "trial",
            "total_script_seconds"
        ],
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(all_results)

print("\nAll repeated benchmarks completed!")
print(f"Combined results saved to: {output}")
