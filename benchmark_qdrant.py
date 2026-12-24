
from pathlib import Path
from time import perf_counter
import csv
import numpy as np

from qdrant_client import QdrantClient, models

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_SIZES = [1000, 5000, 10000]
DIMENSIONS = 128
COLLECTION = "benchmark_qdrant"
BATCH_SIZE = 500
TOP_K = 10
SEARCH_PARAMS = models.SearchParams(exact=True)

client = QdrantClient(
    url="http://127.0.0.1:6333",
    timeout=120
)

queries = np.load(DATA_DIR / "queries_100.npy")
results = []

try:
    for size in DATASET_SIZES:
        print(f"\nBenchmarking Qdrant with {size} vectors...")

        vectors = np.load(
            DATA_DIR / f"vectors_{size}.npy"
        )

        # Recreate the collection for each dataset size.
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=DIMENSIONS,
                distance=models.Distance.COSINE
            )
        )

        # Measure vector insertion time.
        start = perf_counter()

        for offset in range(0, size, BATCH_SIZE):
            batch = vectors[offset:offset + BATCH_SIZE]

            points = [
                models.PointStruct(
                    id=offset + i,
                    vector=vector.tolist()
                )
                for i, vector in enumerate(batch)
            ]

            client.upsert(
                collection_name=COLLECTION,
                points=points,
                wait=True
            )

        insertion_time = perf_counter() - start

        # Confirm that all points were inserted.
        count = client.count(
            collection_name=COLLECTION,
            exact=True
        ).count

        if count != size:
            raise RuntimeError(
                f"Expected {size} points, found {count}"
            )

        # Warm up the query path.
        for query in queries[:10]:
            client.query_points(
                collection_name=COLLECTION,
                query=query.tolist(),
                search_params=SEARCH_PARAMS,
                limit=TOP_K
            )

        # Measure query latency.
        latencies = []

        for query in queries:
            start = perf_counter()

            response = client.query_points(
                collection_name=COLLECTION,
                query=query.tolist(),
                search_params=SEARCH_PARAMS,
                limit=TOP_K
            )

            elapsed_ms = (perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

            if not response.points:
                raise RuntimeError("Search returned no results")

        average_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))

        result = {
            "database": "Qdrant",
            "dataset_size": size,
            "dimensions": DIMENSIONS,
            "insertion_seconds": round(insertion_time, 4),
            "avg_search_ms": round(average_latency, 4),
            "p95_search_ms": round(p95_latency, 4)
        }

        results.append(result)

        print(f"Inserted: {count} vectors")
        print(f"Insertion time: {insertion_time:.4f} seconds")
        print(f"Average search: {average_latency:.4f} ms")
        print(f"P95 search: {p95_latency:.4f} ms")

    output = RESULTS_DIR / "qdrant_results.csv"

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
