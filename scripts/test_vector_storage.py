import hashlib
from uuid import uuid4

from sqlalchemy import select

from app.clients.embedding_client import EmbeddingClient
from app.config.settings import get_settings
from app.database.session import SessionLocal
from app.models.knowledge_document import (
    KnowledgeDocumentEntity,
)
from app.models.knowledge_chunk import (
    KnowledgeChunkEntity,
)


def main():

    settings = get_settings()

    embedding_client = EmbeddingClient(settings)

    content = "Payment failed due to insufficient funds."

    vector = embedding_client.embed_query(content)

    checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()

    document_id = f"TEST-{uuid4().hex[:8]}"

    with SessionLocal.begin() as session:

        document = KnowledgeDocumentEntity(
            tenant_id="BANK001",
            document_id=document_id,
            version=1,
            source="test-vector.txt",
            file_type=".txt",
            checksum=checksum,
            embedding_provider=settings.embedding_provider,
            embedding_model=settings.embedding_model,
            embedding_dimensions=len(vector),
            status="COMPLETED",
            chunk_count=1,
        )

        session.add(document)

        session.flush()

        database_id = document.id

        chunk = KnowledgeChunkEntity(
            knowledge_document_id=database_id,
            chunk_index=0,
            content=content,
            chunk_metadata={
                "source": "test-vector.txt",
                "chunk_index": 0,
            },
            embedding=vector,
        )

        session.add(chunk)

    print("Document saved:", document_id)

    with SessionLocal() as session:

        statement = select(KnowledgeChunkEntity).where(
            KnowledgeChunkEntity.knowledge_document_id == database_id
        )

        result = session.scalars(statement).one()

        print("Chunk ID:", result.id)
        print("Content:", result.content)
        print("Metadata:", result.chunk_metadata)
        print("Dimensions:", len(result.embedding))
        print("First 5 values:", result.embedding[:5])


if __name__ == "__main__":
    main()
