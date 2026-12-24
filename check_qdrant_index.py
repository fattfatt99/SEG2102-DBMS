
from qdrant_client import QdrantClient

client = QdrantClient(url="http://127.0.0.1:6333")

try:
    info = client.get_collection("benchmark_qdrant")

    print("Collection status:", info.status)
    print("Points count:", info.points_count)
    print("Indexed vectors:", info.indexed_vectors_count)

    print("\nHNSW configuration:")
    print(info.config.hnsw_config)

    print("\nOptimizer configuration:")
    print(info.config.optimizer_config)

    print("\nVector configuration:")
    print(info.config.params.vectors)

finally:
    client.close()
