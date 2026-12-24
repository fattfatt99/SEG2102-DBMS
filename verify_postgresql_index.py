
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

queries = np.load(Path("data") / "queries_100.npy")
query = queries[0]

with psycopg.connect(
    host="localhost",
    port=5433,
    dbname="vectordb",
    user="benchmark",
    password="benchmark_local_only"
) as conn:

    register_vector(conn)

    with conn.cursor() as cur:
        # Confirm the HNSW index exists.
        cur.execute("""
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE tablename = 'benchmark_vectors'
        """)

        print("Available indexes:")
        for row in cur.fetchall():
            print(row[0], ":", row[1])

        # Encourage the planner to use an index scan.
        cur.execute("SET enable_seqscan = off")
        cur.execute("SET hnsw.ef_search = 40")

        # Inspect the actual query execution plan.
        cur.execute("""
            EXPLAIN (ANALYZE, BUFFERS)
            SELECT id
            FROM benchmark_vectors
            ORDER BY embedding <=> %s
            LIMIT 10
        """, (query,))

        print("\nPostgreSQL execution plan:")
        for row in cur.fetchall():
            print(row[0])
