from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

    def load(
        self,
        file_path: str,
        document_id: str,
    ) -> list[Document]:

        path = Path(file_path)

        if not path.is_file():
            raise ValueError("Document not found")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document type: {extension}")

        if extension == ".txt":
            loader = TextLoader(
                str(path),
                encoding="utf-8",
            )
        else:
            loader = PyPDFLoader(str(path))

        documents = loader.load()

        valid_documents = []

        for document in documents:

            if not document.page_content.strip():
                continue

            document.metadata.update(
                {
                    "document_id": document_id,
                    "source": path.name,
                    "file_type": extension,
                }
            )

            valid_documents.append(document)

        if not valid_documents:
            raise ValueError("Document contains no readable text")

        return valid_documents
