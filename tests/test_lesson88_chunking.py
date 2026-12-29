import unittest

from langchain_core.documents import Document

from app.rag.document_chunker import DocumentChunker


class TestChunking(unittest.TestCase):

    def test_section_boundaries(self):

        docs = [
            Document(
                page_content=(
                    "Document ID: SOP-PAY-001\n"
                    "Version: 3\n"
                    "Error Code: INSUFFICIENT_FUNDS\n"
                    "Verify available funds.\n"
                    "Error Code: BENEFICIARY_ACCOUNT_INVALID\n"
                    "Verify beneficiary.\n"
                    "General Guidance:\n"
                    "Escalate unresolved issues."
                ),
                metadata={"source": "sop.txt"},
            )
        ]

        chunker = DocumentChunker()

        chunker.validate_identity(
            docs,
            "SOP-PAY-001",
            3,
        )

        result = chunker.split(docs)

        funds = [
            chunk
            for chunk in result
            if chunk.metadata["error_code"] == "INSUFFICIENT_FUNDS"
        ]

        self.assertTrue(funds)

        self.assertTrue(
            all("beneficiary" not in chunk.page_content.lower() for chunk in funds)
        )

        self.assertTrue(all(len(chunk.page_content) <= 500 for chunk in result))

        self.assertTrue(
            all(chunk.metadata["metadata_revision"] == 1 for chunk in result)
        )

        with self.assertRaises(ValueError):

            chunker.validate_identity(
                docs,
                "SOP-PAY-001",
                4,
            )


if __name__ == "__main__":

    unittest.main()
