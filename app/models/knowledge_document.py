from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class KnowledgeDocumentEntity(Base):

    __tablename__ = "knowledge_documents"

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "document_id",
            "version",
            name="uq_knowledge_document_version",
        ),
        CheckConstraint(
            "status IN " "('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED')",
            name="ck_knowledge_document_status",
        ),
        CheckConstraint(
            "version > 0",
            name="ck_knowledge_document_version",
        ),
        CheckConstraint(
            "chunk_count >= 0",
            name="ck_knowledge_document_chunk_count",
        ),
        CheckConstraint(
            "embedding_dimensions > 0",
            name="ck_knowledge_embedding_dimensions",
        ),
        Index(
            "idx_knowledge_tenant_status",
            "tenant_id",
            "status",
        ),
        Index(
            "idx_knowledge_tenant_checksum",
            "tenant_id",
            "checksum",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    tenant_id: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    document_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )

    source: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    file_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    checksum: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    embedding_provider: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    embedding_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    embedding_dimensions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="PENDING",
    )

    chunk_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
