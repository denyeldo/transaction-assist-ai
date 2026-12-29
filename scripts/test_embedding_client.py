from app.clients.embedding_client import EmbeddingClient
from app.config.settings import get_settings


def main():

    settings = get_settings()

    client = EmbeddingClient(settings)

    print("Provider:", settings.embedding_provider)
    print("Model:", settings.embedding_model)

    query = "Why did my payment fail?"

    query_vector = client.embed_query(query)

    print("\nQuery embedding")
    print("Dimensions:", len(query_vector))
    print("First 5 values:", query_vector[:5])

    documents = [
        "Payment failed due to insufficient funds",
        "FX booking service timed out",
        "Beneficiary account is invalid",
        "Transaction reversal requires approval",
    ]

    vectors = client.embed_documents(documents)

    print("\nDocument embeddings")
    print("Documents:", len(documents))
    print("Vectors:", len(vectors))

    for index, vector in enumerate(vectors):

        print(f"Document {index + 1}: " f"{len(vector)} dimensions")


if __name__ == "__main__":
    main()
