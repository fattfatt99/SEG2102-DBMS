
from pathlib import Path
from time import perf_counter
import csv
import time

import numpy as np
from pymongo import MongoClient, UpdateOne

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_SIZES = [1000, 5000, 10000]
DIMENSIONS = 128
BATCH_SIZE = 500
TOP_K = 10

COLLECTION_NAME = "benchmark_mongodb"
INDEX_NAME = "benchmark_vector_index"

client = MongoClient(
    "mongodb://benchmark:benchmark_local_only@localhost:27017/"
    "?authSource=admin&directConnection=true",
    serverSelectionTimeoutMS=10000
)

db = client["vector_benchmark"]
queries = np.load(DATA_DIR / "queries_100.npy")
results = []


def wait_for_index(collection, timeout=180):
    """Wait until the vector search index is queryable."""
    start = perf_counter()

    while perf_counter() - start < timeout:
        indexes = list(collection.list_search_indexes())

        for index in indexes:
            if (
                index.get("name") == INDEX_NAME
                and index.get("queryable") is True
            ):
                return perf_counter() - start

        time.sleep(1)

    raise TimeoutError(
        "MongoDB vector index did not become queryable."
    )


try:
    client.admin.command("ping")
    print("MongoDB connected successfully!")

    for size in DATASET_SIZES:
        print(f"\nBenchmarking MongoDB with {size} vectors...")

        vectors = np.load(
            DATA_DIR / f"vectors_{size}.npy"
        )

        # Remove only the previous benchmark collection.
        db.drop_collection(COLLECTION_NAME)
        collection = db[COLLECTION_NAME]

        # Measure insertion time.
        start = perf_counter()

        for offset in range(0, size, BATCH_SIZE):
            batch = vectors[offset:offset + BATCH_SIZE]

            documents = [
                {
                    "_id": offset + i,
                    "embedding": vector.tolist()
                }
                for i, vector in enumerate(batch)
            ]

            collection.insert_many(documents)

        insertion_time = perf_counter() - start

        # Create vector search index.
        index_start = perf_counter()

        collection.create_search_index(
            {
                "name": INDEX_NAME,
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": DIMENSIONS,
                            "similarity": "cosine"
                        }
                    ]
                }
            }
        )

        index_time = wait_for_index(collection)

        # Warm up vector search.
        for query in queries[:10]:
            list(collection.aggregate([
                {
                    "$vectorSearch": {
                        "index": INDEX_NAME,
                        "path": "embedding",
                        "queryVector": query.tolist(),
                        "numCandidates": 100,
                        "limit": TOP_K
                    }
                },
                {
                    "$project": {
                        "_id": 1,
                        "score": {
                            "$meta": "vectorSearchScore"
                        }
                    }
                }
            ]))

        # Measure query latency.
        latencies = []

        for query in queries:
            start = perf_counter()

            matches = list(collection.aggregate([
                {
                    "$vectorSearch": {
                        "index": INDEX_NAME,
                        "path": "embedding",
                        "queryVector": query.tolist(),
                        "numCandidates": 100,
                        "limit": TOP_K
                    }
                },
                {
                    "$project": {
                        "_id": 1,
                        "score": {
                            "$meta": "vectorSearchScore"
                        }
                    }
                }
            ]))

            elapsed_ms = (perf_counter() - start) * 1000

            if not matches:
                raise RuntimeError(
                    "MongoDB search returned no results."
                )

            latencies.append(elapsed_ms)

        count = collection.count_documents({})

        if count != size:
            raise RuntimeError(
                f"Expected {size} documents, found {count}"
            )

        average_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))

        result = {
            "database": "MongoDB",
            "dataset_size": size,
            "dimensions": DIMENSIONS,
            "insertion_seconds": round(insertion_time, 4),
            "index_seconds": round(index_time, 4),
            "avg_search_ms": round(average_latency, 4),
            "p95_search_ms": round(p95_latency, 4)
        }

        results.append(result)

        print(f"Inserted: {count} vectors")
        print(f"Insertion time: {insertion_time:.4f} seconds")
        print(f"Index readiness time: {index_time:.4f} seconds")
        print(f"Average search: {average_latency:.4f} ms")
        print(f"P95 search: {p95_latency:.4f} ms")

    output = RESULTS_DIR / "mongodb_results.csv"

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
