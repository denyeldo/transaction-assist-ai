from app.rag.document_loader import DocumentLoader
from app.rag.document_chunker import DocumentChunker


def main():

    loader = DocumentLoader()

    chunker = DocumentChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    files = [
        (
            "knowledge_base/payment-sop.txt",
            "SOP-PAY-001",
        ),
        (
            "knowledge_base/fx-sop.txt",
            "SOP-FX-001",
        ),
        (
            "knowledge_base/transaction-reversal-sop.txt",
            "SOP-REV-001",
        ),
    ]

    all_chunks = []

    for file_path, document_id in files:

        documents = loader.load(
            file_path=file_path,
            document_id=document_id,
        )

        chunks = chunker.split(documents)

        all_chunks.extend(chunks)

        print(f"{document_id}: " f"{len(chunks)} chunks generated")

    print("\nTotal chunks:", len(all_chunks))

    for chunk in all_chunks:

        print("\n" + "=" * 60)
        print(chunk.metadata)
        print(chunk.page_content)


if __name__ == "__main__":
    main()
