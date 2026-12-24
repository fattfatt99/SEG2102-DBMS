
from pathlib import Path
import csv

import numpy as np
from qdrant_client import QdrantClient, models

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

vectors = np.load(DATA_DIR / "vectors_10000.npy")
queries = np.load(DATA_DIR / "queries_100.npy")

TOP_K = 10

client = QdrantClient(
    url="http://127.0.0.1:6333",
    timeout=120
)

try:
    info = client.get_collection("benchmark_qdrant")

    if info.points_count != 10000:
        raise RuntimeError("Expected 10,000 vectors.")

    if (info.indexed_vectors_count or 0) < 10000:
        raise RuntimeError("HNSW indexing is incomplete.")

    recalls = []

    for query in queries:
        # Exact cosine neighbours for normalized vectors.
        similarities = vectors @ query
        exact_ids = set(
            np.argsort(-similarities, kind="stable")[:TOP_K]
        )

        # Indexed approximate search.
        response = client.query_points(
            collection_name="benchmark_qdrant",
            query=query.tolist(),
            limit=TOP_K,
            search_params=models.SearchParams(
                hnsw_ef=40,
                exact=False
            )
        )

        retrieved_ids = {
            point.id for point in response.points
        }

        recall = len(exact_ids & retrieved_ids) / TOP_K
        recalls.append(recall)

    mean_recall = float(np.mean(recalls))

    print(f"Qdrant indexed Recall@10: {mean_recall:.2%}")

    output = RESULTS_DIR / "qdrant_indexed_recall.csv"

    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "database",
            "dataset_size",
            "hnsw_ef",
            "recall_at_10"
        ])
        writer.writerow([
            "Qdrant",
            10000,
            40,
            round(mean_recall, 4)
        ])

    print(f"Results saved to {output}")

finally:
    client.close()
