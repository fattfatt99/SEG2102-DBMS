"""Read-only follow-up after indexing. Saves IDs separately from original recall measurements."""
import os, json, sys
os.environ['PGHOSTADDR']='127.0.0.1'
os.environ['PGCONNECT_TIMEOUT']='8'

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
    info=qdrant.get_collection("benchmark_qdrant")
    print("Qdrant",qdrant.info().version,"points",info.points_count,"indexed",info.indexed_vectors_count)
    print("MongoDB",mongo.server_info()["version"],"documents",mongo.vector_benchmark.benchmark_mongodb.count_documents({}))
    print("PostgreSQL",pg.execute("SHOW server_version").fetchone()[0])
    print("pgvector",pg.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],"rows",pg.execute("SELECT count(*) FROM benchmark_vectors").fetchone()[0])
    assert info.indexed_vectors_count==10000
    vectors=np.load(DATA_DIR/"vectors_10000.npy")
    rows=[]
    for i,x in enumerate(queries,1):
        rows.append(dict(query=i,reference=sorted(exact_top_k(vectors,x)),exact=search_qdrant(x),mongo=search_mongodb(x),pgvector=search_postgresql(x),indexed=[p.id for p in qdrant.query_points(collection_name="benchmark_qdrant",query=x.tolist(),limit=10,search_params=models.SearchParams(hnsw_ef=40,exact=False)).points]))
    assert len(rows)==100
    for k in ("exact","mongo","pgvector","indexed"):
        assert all(len(set(r[k]))==10 for r in rows)
        hits=sum(len(set(r[k]) & set(r["reference"])) for r in rows)
        print(f"{k:12}  {hits:4}/1000 matches   Recall@10 = {hits/1000:.1%}")
    path=RESULTS_DIR/"followup_neighbors.jsonl"
    path.write_text("".join(json.dumps(r)+chr(10) for r in rows))
    print("Saved",path)
finally:
    qdrant.close()
    mongo.close()
    pg.close()
