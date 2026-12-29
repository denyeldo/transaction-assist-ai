from sqlalchemy import text

from app.clients.embedding_client import EmbeddingClient
from app.config.settings import get_settings
from app.database.session import SessionLocal


def main():

    settings = get_settings()

    client = EmbeddingClient(settings)

    query_vector = client.embed_query("Payment failed due to insufficient funds")

    vector_text = "[" + ",".join(str(value) for value in query_vector) + "]"

    statement = text("""
        EXPLAIN (ANALYZE, BUFFERS)
        SELECT
            id,
            content,
            1 - (
                embedding <=> CAST(:vector AS vector)
            ) AS similarity
        FROM knowledge_chunks
        ORDER BY
            embedding <=> CAST(:vector AS vector)
        LIMIT 5
    """)

    with SessionLocal() as session:

        session.execute(text("SET LOCAL hnsw.ef_search = 100"))

        results = session.execute(
            statement,
            {"vector": vector_text},
        )

        print("Query execution plan:")

        for row in results:
            print(row[0])


if __name__ == "__main__":
    main()
