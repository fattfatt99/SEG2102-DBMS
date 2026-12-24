
from pathlib import Path
from time import perf_counter
import csv

import numpy as np
from qdrant_client import QdrantClient, models

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

COLLECTION = "benchmark_qdrant"
TOP_K = 10
TRIALS = 5

queries = np.load(DATA_DIR / "queries_100.npy")

client = QdrantClient(
    url="http://127.0.0.1:6333",
    timeout=120
)

try:
    info = client.get_collection(COLLECTION)

    print("Collection status:", info.status)
    print("Total vectors:", info.points_count)
    print("Indexed vectors:", info.indexed_vectors_count)

    if info.points_count != 10000:
        raise RuntimeError("Expected 10,000 vectors.")

    if (info.indexed_vectors_count or 0) < 10000:
        raise RuntimeError("HNSW indexing is incomplete.")

    results = []

    for trial in range(1, TRIALS + 1):
        print(f"\nTrial {trial}/{TRIALS}")

        # Warm up the search path.
        for query in queries[:10]:
            client.query_points(
                collection_name=COLLECTION,
                query=query.tolist(),
                limit=TOP_K,
                search_params=models.SearchParams(
                    hnsw_ef=40,
                    exact=False
                )
            )

        latencies = []

        for query in queries:
            start = perf_counter()

            response = client.query_points(
                collection_name=COLLECTION,
                query=query.tolist(),
                limit=TOP_K,
                search_params=models.SearchParams(
                    hnsw_ef=40,
                    exact=False
                )
            )

            elapsed_ms = (perf_counter() - start) * 1000

            if len(response.points) != TOP_K:
                raise RuntimeError("Unexpected result count.")

            latencies.append(elapsed_ms)

        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))

        results.append({
            "database": "Qdrant",
            "dataset_size": 10000,
            "trial": trial,
            "avg_search_ms": round(avg_latency, 4),
            "p95_search_ms": round(p95_latency, 4)
        })

        print(f"Average latency: {avg_latency:.4f} ms")
        print(f"P95 latency: {p95_latency:.4f} ms")

    output = RESULTS_DIR / "qdrant_indexed_results.csv"

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output}")

finally:
    client.close()
