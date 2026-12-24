
from pathlib import Path
import csv
import numpy as np
import psycopg

from pgvector.psycopg import register_vector
from qdrant_client import QdrantClient, models
from pymongo import MongoClient

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_SIZES = [1000, 5000, 10000]
TOP_K = 10
QDRANT_SEARCH_PARAMS = models.SearchParams(exact=True)

queries = np.load(DATA_DIR / "queries_100.npy")

qdrant = QdrantClient(
    url="http://127.0.0.1:6333",
    timeout=120
)

mongo = MongoClient(
    "mongodb://benchmark:benchmark_local_only@localhost:27017/"
    "?authSource=admin&directConnection=true",
    serverSelectionTimeoutMS=10000
)

pg = psycopg.connect(
    host="localhost",
    port=5433,
    dbname="vectordb",
    user="benchmark",
    password="benchmark_local_only"
)
register_vector(pg)


def exact_top_k(vectors, query):
    """Calculate exact neighbours using cosine similarity."""
    similarities = vectors @ query
    return set(
        np.argsort(-similarities, kind="stable")[:TOP_K].tolist()
    )


def calculate_recall(retrieved_ids, exact_ids):
    return len(set(retrieved_ids) & exact_ids) / TOP_K


def search_qdrant(query):
    response = qdrant.query_points(
        collection_name="benchmark_qdrant",
        query=query.tolist(),
        search_params=QDRANT_SEARCH_PARAMS,
        limit=TOP_K
    )
    return [point.id for point in response.points]


def search_mongodb(query):
    collection = mongo["vector_benchmark"]["benchmark_mongodb"]

    results = collection.aggregate([
        {
            "$vectorSearch": {
                "index": "benchmark_vector_index",
                "path": "embedding",
                "queryVector": query.tolist(),
                "numCandidates": 100,
                "limit": TOP_K
            }
        },
        {
            "$project": {"_id": 1}
        }
    ])

    return [doc["_id"] for doc in results]


def search_postgresql(query):
    with pg.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = 40")
        cur.execute(
            """
            SELECT id
            FROM benchmark_vectors
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query, TOP_K)
        )
        return [row[0] for row in cur.fetchall()]


try:
    print("Evaluating Recall@10...")

    # IMPORTANT:
    # The existing benchmark scripts overwrite their collections
    # or tables as dataset sizes increase.
    # Therefore, they retain only the final 10,000-vector dataset.
    size = 10000
    vectors = np.load(DATA_DIR / f"vectors_{size}.npy")

    recalls = {
        "Qdrant": [],
        "MongoDB": [],
        "PostgreSQL pgvector": []
    }

    for query in queries:
        exact_ids = exact_top_k(vectors, query)

        recalls["Qdrant"].append(
            calculate_recall(search_qdrant(query), exact_ids)
        )

        recalls["MongoDB"].append(
            calculate_recall(search_mongodb(query), exact_ids)
        )

        recalls["PostgreSQL pgvector"].append(
            calculate_recall(search_postgresql(query), exact_ids)
        )

    output = RESULTS_DIR / "recall_results.csv"

    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "database",
            "dataset_size",
            "recall_at_10"
        ])

        for database, values in recalls.items():
            mean_recall = float(np.mean(values))

            writer.writerow([
                database,
                size,
                round(mean_recall, 4)
            ])

            print(
                f"{database}: Recall@10 = {mean_recall:.2%}"
            )

    print(f"\nResults saved to {output}")

finally:
    qdrant.close()
    mongo.close()
    pg.close()
