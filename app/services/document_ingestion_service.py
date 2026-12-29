import hashlib
import logging

from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

from app.repositories.metadata_knowledge_repository import (
    MetadataKnowledgeRepository,
)

from app.rag.document_chunker import DocumentChunker

from app.schemas.knowledge import (
    DocumentIngestionRequest,
    KnowledgeDocument,
)


logger = logging.getLogger(__name__)


class DuplicateDocumentError(ValueError):
    pass


class DocumentIngestionService:

    MAX_FILE_SIZE = 10 * 1024 * 1024

    def __init__(
        self,
        repository,
        document_loader=None,
        document_chunker=None,
        embedding_client=None,
        *,
        loader=None,
        chunker=None,
    ):

        self.repository = MetadataKnowledgeRepository()

        self.chunker = (
            document_chunker
            or chunker
            or DocumentChunker()
        )

        self.embedding_client = embedding_client

    def ingest(
        self,
        request: DocumentIngestionRequest,
        filename: str,
        file_bytes: bytes,
    ) -> KnowledgeDocument:

        source = Path(filename).name

        extension = Path(source).suffix.lower()

        if (
            not source
            or source != filename
            or extension not in {".txt", ".pdf"}
        ):
            raise ValueError(
                "Only TXT and PDF files with "
                "a safe filename are accepted"
            )

        if (
            not file_bytes
            or len(file_bytes) > self.MAX_FILE_SIZE
        ):
            raise ValueError(
                "File must contain 1 byte to 10 MB"
            )

        if extension == ".txt":

            file_bytes.decode("utf-8")

        elif not file_bytes.startswith(b"%PDF-"):

            raise ValueError(
                "Invalid PDF header"
            )

        with TemporaryDirectory() as temp:

            path = Path(temp) / source

            path.write_bytes(file_bytes)

            if extension == ".txt":

                documents = TextLoader(
                    str(path),
                    encoding="utf-8",
                ).load()

            else:

                documents = PyPDFLoader(
                    str(path)
                ).load()

        self.chunker.validate_identity(
            documents,
            request.document_id,
            request.version,
        )

        for doc in documents:

            doc.metadata.update(
                source=source,
                document_id=request.document_id,
                file_type=extension,
                tenant_id=request.tenant_id,
                version=request.version,
                identity_validated=True,
            )

        chunks = self.chunker.split(documents)

        if not chunks:
            raise ValueError("No chunks found")

        settings = self.embedding_client.settings

        registry_id = self.repository.register(
            tenant_id=request.tenant_id,
            document_id=request.document_id,
            version=request.version,
            source=source,
            file_type=extension,
            checksum=hashlib.sha256(
                file_bytes
            ).hexdigest(),
            embedding_provider=(
                settings.embedding_provider
            ),
            embedding_model=(
                settings.embedding_model
            ),
            embedding_dimensions=768,
            status="PROCESSING",
            chunk_count=0,
            error_message=None,
        )

        if registry_id is None:
            raise DuplicateDocumentError(
                "This document version already exists"
            )

        try:

            vectors = (
                self.embedding_client.embed_documents(
                    [
                        chunk.page_content
                        for chunk in chunks
                    ]
                )
            )

            if (
                len(vectors) != len(chunks)
                or any(
                    len(v) != 768 for v in vectors
                )
            ):
                raise ValueError(
                    "Embedding count or dimensions mismatch"
                )

            return self.repository.complete(
                registry_id,
                chunks,
                vectors,
            )

        except Exception:

            logger.exception(
                "Ingestion failed for registry ID %s",
                registry_id,
            )

            self.repository.fail(registry_id)

            raise