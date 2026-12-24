"""Compare Qdrant query latency over two local addresses."""
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import perf_counter
import csv

import numpy as np
from qdrant_client import QdrantClient, models

ADDRESSES = ("localhost", "127.0.0.1")
COLLECTION = "benchmark_qdrant"
TOP_K = 10
SEARCH_PARAMS = models.SearchParams(hnsw_ef=40, exact=False)


def search(client, query):
    response = client.query_points(
        collection_name=COLLECTION,
        query=query,
        search_params=SEARCH_PARAMS,
        limit=TOP_K,
    )
    count = len(response.points)
    if count != TOP_K:
        raise RuntimeError(f"Expected {TOP_K} results, received {count}.")
    return count


def main():
    queries = np.load(Path("data") / "queries_100.npy")
    observations = []

    with ExitStack() as resources:
        clients = {}
        for address in ADDRESSES:
            client = QdrantClient(url=f"http://{address}:6333", timeout=30)
            resources.callback(client.close)
            clients[address] = client

            info = client.get_collection(COLLECTION)
            print(f"{address}: {info.points_count} points, "
                  f"{info.indexed_vectors_count} indexed")
            if info.points_count != 10000 or (info.indexed_vectors_count or 0) < 10000:
                raise RuntimeError("Load and index all 10,000 vectors before running this diagnostic.")
            search(client, queries[0].tolist())

        for query_number, vector in enumerate(queries[:5], start=1):
            query = vector.tolist()
            address_order = ADDRESSES if query_number % 2 else ADDRESSES[::-1]
            for order, address in enumerate(address_order, start=1):
                start = perf_counter()
                count = search(clients[address], query)
                latency_ms = (perf_counter() - start) * 1000
                observations.append({
                    "address": address,
                    "query_number": query_number,
                    "order_within_pair": order,
                    "latency_ms": round(latency_ms, 4),
                    "returned_points": count,
                })
                print(f"Query {query_number}, {address}: {latency_ms:.2f} ms")

    output = Path("results") / "qdrant_connection_diagnostic.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)

    for address in ADDRESSES:
        latencies = [
            row["latency_ms"] for row in observations if row["address"] == address
        ]
        print(f"{address} mean: {mean(latencies):.2f} ms")
    print(f"Saved individual measurements to {output}")


if __name__ == "__main__":
    main()
