
import time
from qdrant_client import QdrantClient, models

COLLECTION = "benchmark_qdrant"

client = QdrantClient(
    url="http://127.0.0.1:6333",
    timeout=120
)

try:
    print("Updating Qdrant indexing configuration...")

    client.update_collection(
        collection_name=COLLECTION,
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100,
            full_scan_threshold=10
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=100
        )
    )

    print("Waiting for Qdrant optimization...")

    for attempt in range(60):
        info = client.get_collection(COLLECTION)

        print(
            f"Check {attempt + 1}: "
            f"status={info.status}, "
            f"indexed_vectors={info.indexed_vectors_count}"
        )

        if (
            info.indexed_vectors_count is not None
            and info.indexed_vectors_count > 0
            and str(info.status).lower().endswith("green")
        ):
            print("\nHNSW indexing detected!")
            break

        time.sleep(2)
    else:
        print(
            "\nNo indexed vectors detected within 120 seconds. "
            "Check Qdrant logs and optimizer status."
        )

finally:
    client.close()
