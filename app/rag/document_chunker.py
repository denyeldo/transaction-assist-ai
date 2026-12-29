import re

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

SECTION = re.compile(
    r"^[ \t]*(?:Error[ \t]+Code[ \t]*:[ \t]*"
    r"(?P<code>[A-Z][A-Z0-9_]{0,99})"
    r"|General[ \t]+Guidance[ \t]*:)[ \t]*\r?$",
    re.I | re.M,
)

VERSION = re.compile(
    r"^[ \t]*Version[ \t]*:[ \t]*([^\r\n]+)",
    re.I | re.M,
)

DOC_ID = re.compile(
    r"^[ \t]*Document[ \t]+ID[ \t]*:[ \t]*([^\r\n]+)",
    re.I | re.M,
)


class DocumentChunker:

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=100,
    ):
        if not 0 <= chunk_overlap < chunk_size or chunk_size < 200:
            raise ValueError("Invalid chunk size/overlap")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def validate_identity(
        documents,
        document_id: str,
        version: int,
    ):
        text = "\n".join(doc.page_content for doc in documents)

        ids = [x.strip() for x in DOC_ID.findall(text)]

        versions = [x.strip() for x in VERSION.findall(text)]

        if not ids or any(x != document_id for x in ids):
            raise ValueError("Document ID header is missing " "or differs from upload")

        if not versions:
            raise ValueError("Version header is required")

        for value in versions:

            if not re.fullmatch(
                r"[0-9]+(?:\.0+)?",
                value,
            ):
                raise ValueError("Version must be an integer " "or integer.0")

            if int(value.split(".")[0]) != version:
                raise ValueError("Document version header " "differs from upload")

    def split(
        self,
        documents: list[Document],
    ) -> list[Document]:

        chunks = []
        active_code = None
        previous_identity = None

        for doc in documents:

            identity = (
                doc.metadata.get("source"),
                doc.metadata.get("document_id"),
            )

            if previous_identity != identity:
                active_code = None
                previous_identity = identity

            text = doc.page_content
            start = 0

            def append_section(end):

                body = text[start:end]

                if not body.strip():
                    return

                prefix = f"Error Code: {active_code}\n" if active_code else ""

                body_size = self.chunk_size - len(prefix)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=body_size,
                    chunk_overlap=min(
                        self.chunk_overlap,
                        body_size - 1,
                    ),
                    add_start_index=True,
                    separators=[
                        "\n\n",
                        "\n",
                        " ",
                        "",
                    ],
                )

                for part in splitter.create_documents(
                    [body],
                    [dict(doc.metadata)],
                ):

                    offset = part.metadata.pop(
                        "start_index",
                        -1,
                    )

                    content = prefix + part.page_content

                    metadata = {
                        **part.metadata,
                        "error_code": active_code,
                        "chunk_index": len(chunks),
                        "chunk_length": len(content),
                        "start_index": (start + offset if offset >= 0 else None),
                        "offset_basis": (
                            "page" if "page" in doc.metadata else "document"
                        ),
                        "metadata_revision": 1,
                    }

                    chunks.append(
                        Document(
                            page_content=content,
                            metadata=metadata,
                        )
                    )

            for match in SECTION.finditer(text):

                append_section(match.start())

                active_code = match.group("code")

                if active_code:
                    active_code = active_code.upper()

                start = match.end()

            append_section(len(text))

        return chunks
