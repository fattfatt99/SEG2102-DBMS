
from pathlib import Path
from time import perf_counter
import csv

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_SIZES = [1000, 5000, 10000]
DIMENSIONS = 128
BATCH_SIZE = 500
TOP_K = 10

queries = np.load(DATA_DIR / "queries_100.npy")

results = []

with psycopg.connect(
    host="localhost",
    port=5433,
    dbname="vectordb",
    user="benchmark",
    password="benchmark_local_only"
) as conn:

    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)

    for size in DATASET_SIZES:
        print(f"\nBenchmarking PostgreSQL with {size} vectors...")

        vectors = np.load(
            DATA_DIR / f"vectors_{size}.npy"
        )

        # Create a fresh table for each dataset size.
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS benchmark_vectors")
            cur.execute(f"""
                CREATE TABLE benchmark_vectors (
                    id INTEGER PRIMARY KEY,
                    embedding VECTOR({DIMENSIONS})
                )
            """)
        conn.commit()

        # Measure insertion time.
        start = perf_counter()

        with conn.cursor() as cur:
            for offset in range(0, size, BATCH_SIZE):
                batch = vectors[offset:offset + BATCH_SIZE]

                records = [
                    (offset + i, vector)
                    for i, vector in enumerate(batch)
                ]

                cur.executemany(
                    """
                    INSERT INTO benchmark_vectors (id, embedding)
                    VALUES (%s, %s)
                    """,
                    records
                )

        conn.commit()
        insertion_time = perf_counter() - start

        # Measure HNSW index construction.
        start = perf_counter()

        with conn.cursor() as cur:
            cur.execute("""
                CREATE INDEX benchmark_vectors_hnsw_idx
                ON benchmark_vectors
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
            """)

        conn.commit()
        index_time = perf_counter() - start

        # Update planner statistics.
        conn.execute("ANALYZE benchmark_vectors")
        conn.commit()

        # Use a fixed HNSW search parameter.
        conn.execute("SET hnsw.ef_search = 40")
        conn.commit()

        # Verify inserted row count.
        count = conn.execute(
            "SELECT COUNT(*) FROM benchmark_vectors"
        ).fetchone()[0]

        if count != size:
            raise RuntimeError(
                f"Expected {size} vectors, found {count}"
            )

        # Warm up the database query path.
        with conn.cursor() as cur:
            for query in queries[:10]:
                cur.execute(
                    """
                    SELECT id
                    FROM benchmark_vectors
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (query, TOP_K)
                )
                cur.fetchall()

        # Measure query latency.
        latencies = []

        with conn.cursor() as cur:
            for query in queries:
                start = perf_counter()

                cur.execute(
                    """
                    SELECT id
                    FROM benchmark_vectors
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (query, TOP_K)
                )

                matches = cur.fetchall()
                elapsed_ms = (perf_counter() - start) * 1000

                if not matches:
                    raise RuntimeError(
                        "Search returned no results"
                    )

                latencies.append(elapsed_ms)

        average_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))

        result = {
            "database": "PostgreSQL pgvector",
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
        print(f"HNSW index time: {index_time:.4f} seconds")
        print(f"Average search: {average_latency:.4f} ms")
        print(f"P95 search: {p95_latency:.4f} ms")

output = RESULTS_DIR / "postgresql_results.csv"

with output.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to {output}")
