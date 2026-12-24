
from pathlib import Path
import numpy as np

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

DATASET_SIZES = [1000, 5000, 10000]
DIMENSIONS = 128
QUERY_COUNT = 100
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# Generate one shared dataset for fair comparison.
vectors = rng.normal(
    size=(max(DATASET_SIZES), DIMENSIONS)
).astype(np.float32)

# Normalize vectors for cosine similarity.
vectors /= np.linalg.norm(
    vectors, axis=1, keepdims=True
)

# Generate reproducible query vectors.
queries = rng.normal(
    size=(QUERY_COUNT, DIMENSIONS)
).astype(np.float32)

queries /= np.linalg.norm(
    queries, axis=1, keepdims=True
)

# Save each dataset size.
for size in DATASET_SIZES:
    path = DATA_DIR / f"vectors_{size}.npy"
    np.save(path, vectors[:size])

    print(f"Created {path} with shape {vectors[:size].shape}")

# Save shared queries.
query_path = DATA_DIR / "queries_100.npy"
np.save(query_path, queries)

print(f"Created {query_path} with shape {queries.shape}")
print("\nDataset generation completed successfully!")
