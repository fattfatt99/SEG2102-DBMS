
from pathlib import Path
import pandas as pd
import numpy as np

RESULTS_DIR = Path("results_repeated")
DATA_DIR = Path("data")

EXPECTED_DATABASES = {
    "Qdrant",
    "MongoDB",
    "PostgreSQL pgvector"
}

EXPECTED_SIZES = {1000, 5000, 10000}
EXPECTED_TRIALS = {1, 2, 3, 4, 5}
EXPECTED_DIMENSIONS = 128

errors = []

def check(condition, message):
    if condition:
        print(f"[PASS] {message}")
    else:
        print(f"[FAIL] {message}")
        errors.append(message)


print("\n=== DATASET VALIDATION ===")

for size in sorted(EXPECTED_SIZES):
    path = DATA_DIR / f"vectors_{size}.npy"

    if not path.exists():
        check(False, f"Dataset {size} exists")
        continue

    vectors = np.load(path)

    check(
        vectors.shape == (size, EXPECTED_DIMENSIONS),
        f"Dataset {size}: correct shape"
    )

    check(
        np.isfinite(vectors).all(),
        f"Dataset {size}: no NaN or infinity"
    )

    norms = np.linalg.norm(vectors, axis=1)

    check(
        np.allclose(norms, 1.0, atol=1e-5),
        f"Dataset {size}: normalized vectors"
    )

queries_path = DATA_DIR / "queries_100.npy"

if queries_path.exists():
    queries = np.load(queries_path)

    check(
        queries.shape == (100, EXPECTED_DIMENSIONS),
        "Query dataset: correct shape"
    )
else:
    check(False, "Query dataset exists")


print("\n=== REPEATED BENCHMARK VALIDATION ===")

results_path = RESULTS_DIR / "all_trials.csv"

if not results_path.exists():
    raise FileNotFoundError(
        "Missing results_repeated/all_trials.csv. "
        "Complete Step 15 first."
    )

df = pd.read_csv(results_path)

check(
    len(df) == 45,
    "45 experimental result rows"
)

check(
    set(df["database"]) == EXPECTED_DATABASES,
    "All three databases included"
)

check(
    set(df["dataset_size"]) == EXPECTED_SIZES,
    "All dataset sizes included"
)

check(
    (df["dimensions"] == EXPECTED_DIMENSIONS).all(),
    "All experiments use 128 dimensions"
)

for (database, size), group in df.groupby(
    ["database", "dataset_size"]
):
    check(
        len(group) == 5
        and set(group["trial"]) == EXPECTED_TRIALS,
        f"{database}, {size}: five complete trials"
    )

for metric in [
    "insertion_seconds",
    "avg_search_ms",
    "p95_search_ms"
]:
    values = pd.to_numeric(df[metric], errors="coerce")

    check(
        values.notna().all()
        and np.isfinite(values).all()
        and (values >= 0).all(),
        f"{metric}: valid non-negative measurements"
    )

check(
    (
        df["p95_search_ms"] >= df["avg_search_ms"]
    ).all(),
    "P95 latency is at least average latency"
)


print("\n=== SUMMARY VALIDATION ===")

summary_path = RESULTS_DIR / "summary_statistics.csv"

check(
    summary_path.exists(),
    "Summary statistics file exists"
)

if summary_path.exists():
    summary = pd.read_csv(summary_path)

    check(
        len(summary) == 9,
        "Nine database-size summary rows"
    )


print("\n=== VALIDATION SUMMARY ===")

if errors:
    print(f"\nValidation failed: {len(errors)} issue(s).")

    for error in errors:
        print(f"- {error}")
else:
    print("\nAll automated validation checks passed!")
