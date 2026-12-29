from sqlalchemy import select, update, func, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import aliased

from app.database.session import SessionLocal
from app.models.knowledge_document import KnowledgeDocumentEntity
from app.models.knowledge_chunk import KnowledgeChunkEntity
from app.schemas.knowledge import KnowledgeSearchResult


class DuplicateDocumentError(Exception):
    pass


class DocumentStateError(Exception):
    pass


class KnowledgeRepository:

    def register_document(
        self,
        document: KnowledgeDocumentEntity,
    ) -> int:

        with SessionLocal.begin() as session:

            statement = (
                insert(KnowledgeDocumentEntity)
                .values(
                    tenant_id=document.tenant_id,
                    document_id=document.document_id,
                    version=document.version,
                    source=document.source,
                    file_type=document.file_type,
                    checksum=document.checksum,
                    embedding_provider=document.embedding_provider,
                    embedding_model=document.embedding_model,
                    embedding_dimensions=document.embedding_dimensions,
                    status="PENDING",
                    chunk_count=0,
                )
                .on_conflict_do_nothing(constraint="uq_knowledge_document_version")
                .returning(KnowledgeDocumentEntity.id)
            )

            document_id = session.execute(statement).scalar_one_or_none()

            if document_id is None:
                raise DuplicateDocumentError("Document version already exists")

            return document_id

    def mark_processing(
        self,
        database_id: int,
    ) -> None:

        with SessionLocal.begin() as session:

            statement = (
                update(KnowledgeDocumentEntity)
                .where(
                    KnowledgeDocumentEntity.id == database_id,
                    KnowledgeDocumentEntity.status == "PENDING",
                )
                .values(
                    status="PROCESSING",
                    updated_at=func.now(),
                )
            )

            result = session.execute(statement)

            if result.rowcount != 1:
                raise DocumentStateError("Document cannot move to PROCESSING")

    def complete_document(
        self,
        database_id: int,
        chunks: list[KnowledgeChunkEntity],
    ) -> None:

        if not chunks:
            raise ValueError("Document has no chunks")

        if any(chunk.knowledge_document_id != database_id for chunk in chunks):
            raise ValueError("Invalid document reference")

        with SessionLocal.begin() as session:

            statement = (
                update(KnowledgeDocumentEntity)
                .where(
                    KnowledgeDocumentEntity.id == database_id,
                    KnowledgeDocumentEntity.status == "PROCESSING",
                )
                .values(
                    status="COMPLETED",
                    chunk_count=len(chunks),
                    error_message=None,
                    updated_at=func.now(),
                )
            )

            result = session.execute(statement)

            if result.rowcount != 1:
                raise DocumentStateError("Document cannot move to COMPLETED")

            session.add_all(chunks)

    def mark_failed(
        self,
        database_id: int,
        error_message: str,
    ) -> None:

        with SessionLocal.begin() as session:

            statement = (
                update(KnowledgeDocumentEntity)
                .where(
                    KnowledgeDocumentEntity.id == database_id,
                    KnowledgeDocumentEntity.status == "PROCESSING",
                )
                .values(
                    status="FAILED",
                    error_message=error_message,
                    updated_at=func.now(),
                )
            )

            result = session.execute(statement)

            if result.rowcount != 1:
                raise DocumentStateError("Document cannot move to FAILED")

    def find_by_id(
        self,
        database_id: int,
    ) -> KnowledgeDocumentEntity | None:

        with SessionLocal() as session:

            return session.get(
                KnowledgeDocumentEntity,
                database_id,
            )

    def find_by_document_version(
        self,
        tenant_id: str,
        document_id: str,
        version: int,
    ) -> KnowledgeDocumentEntity | None:

        with SessionLocal() as session:

            statement = select(KnowledgeDocumentEntity).where(
                KnowledgeDocumentEntity.tenant_id == tenant_id,
                KnowledgeDocumentEntity.document_id == document_id,
                KnowledgeDocumentEntity.version == version,
            )

            return session.scalars(statement).one_or_none()

    def search(
        self,
        tenant_id: str,
        query_vector: list[float],
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        top_k: int = 5,
        min_similarity: float = 0.3,
        document_id: str | None = None,
        version: int | None = None,
    ) -> list[KnowledgeSearchResult]:

        document = KnowledgeDocumentEntity
        chunk = KnowledgeChunkEntity

        distance = chunk.embedding.cosine_distance(query_vector)

        statement = (
            select(
                chunk.id.label("chunk_id"),
                document.document_id,
                document.version,
                document.source,
                chunk.chunk_index,
                chunk.content,
                chunk.chunk_metadata,
                (1 - distance).label("similarity"),
            )
            .join(
                document,
                chunk.knowledge_document_id == document.id,
            )
            .where(
                document.tenant_id == tenant_id,
                document.status == "COMPLETED",
                document.embedding_provider == embedding_provider,
                document.embedding_model == embedding_model,
                document.embedding_dimensions == embedding_dimensions,
                distance <= 1 - min_similarity,
            )
        )

        if document_id is not None:
            statement = statement.where(document.document_id == document_id)

        if version is not None:
            statement = statement.where(document.version == version)

        else:

            newer_document = aliased(KnowledgeDocumentEntity)

            newer_version_exists = (
                select(newer_document.id)
                .where(
                    newer_document.tenant_id == document.tenant_id,
                    newer_document.document_id == document.document_id,
                    newer_document.version > document.version,
                    newer_document.status == "COMPLETED",
                )
                .correlate(document)
                .exists()
            )

            statement = statement.where(~newer_version_exists)

        statement = statement.order_by(distance.asc()).limit(top_k)

        with SessionLocal() as session:

            session.execute(text("SET LOCAL hnsw.ef_search = 100"))

            rows = session.execute(statement).mappings().all()

            return [KnowledgeSearchResult.model_validate(dict(row)) for row in rows]
