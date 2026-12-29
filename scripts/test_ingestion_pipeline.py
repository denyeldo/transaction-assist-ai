from app.clients.embedding_client import EmbeddingClient
from app.config.settings import get_settings
from app.rag.document_loader import DocumentLoader
from app.rag.document_chunker import DocumentChunker


def main():

    settings = get_settings()

    loader = DocumentLoader()

    chunker = DocumentChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    embedding_client = EmbeddingClient(settings)

    documents = loader.load(
        file_path="knowledge_base/payment-sop.txt",
        document_id="SOP-PAY-001",
    )

    chunks = chunker.split(documents)

    texts = [chunk.page_content for chunk in chunks]

    vectors = embedding_client.embed_documents(texts)

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Embeddings:", len(vectors))

    for chunk, vector in zip(chunks, vectors):

        print("\n" + "=" * 60)

        print("Metadata:", chunk.metadata)

        print("Content:", chunk.page_content)

        print("Dimensions:", len(vector))

        print("First 5 values:", vector[:5])


if __name__ == "__main__":
    main()
