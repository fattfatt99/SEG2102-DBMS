
from qdrant_client import QdrantClient
from pymongo import MongoClient
import psycopg


def test_qdrant():
    print("\nTesting Qdrant...")

    try:
        client = QdrantClient(url="http://localhost:6333", timeout=10)
        collections = client.get_collections()

        print("Qdrant connected successfully!")
        print("Collections:", [c.name for c in collections.collections])

        client.close()
    except Exception as e:
        print("Qdrant connection failed:", e)


def test_mongodb():
    print("\nTesting MongoDB...")

    client = None

    try:
        client = MongoClient(
            "mongodb://benchmark:benchmark_local_only@localhost:27017/"
            "?authSource=admin&directConnection=true",
            serverSelectionTimeoutMS=10000
        )

        client.admin.command("ping")

        db = client["vector_benchmark"]
        count = db["test_vectors"].count_documents({})

        print("MongoDB connected successfully!")
        print("Test documents:", count)

    except Exception as e:
        print("MongoDB connection failed:", e)

    finally:
        if client is not None:
            client.close()


def test_postgresql():
    print("\nTesting PostgreSQL + pgvector...")

    try:
        with psycopg.connect(
            host="localhost",
            port=5433,
            dbname="vectordb",
            user="benchmark",
            password="benchmark_local_only",
            connect_timeout=10
        ) as conn:

            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                version = cur.fetchone()[0]

                cur.execute(
                    "SELECT extversion FROM pg_extension "
                    "WHERE extname = 'vector';"
                )
                extension = cur.fetchone()

                print("PostgreSQL connected successfully!")
                print("PostgreSQL:", version.split(",")[0])
                print("pgvector:", extension[0] if extension else "Not enabled")

    except Exception as e:
        print("PostgreSQL connection failed:", e)


if __name__ == "__main__":
    print("SEG2102 - Database Connection Test")
    print("=" * 40)

    test_qdrant()
    test_mongodb()
    test_postgresql()

    print("\nConnection testing completed.")
