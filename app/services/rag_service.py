from app.schemas.chat import Citation

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
)


class RAGService:

    def __init__(
        self,
        knowledge_search_service,
        tenant_id: str = "BANK001",
    ):

        self.knowledge_search_service = knowledge_search_service

        self.tenant_id = tenant_id

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.3,
        error_code: str | None = None,
    ) -> dict:

        response = self.knowledge_search_service.search(
            KnowledgeSearchRequest(
                tenant_id=self.tenant_id,
                query=query,
                top_k=top_k,
                min_similarity=min_similarity,
                error_code=error_code,
            )
        )

        return {
            "status": "SUCCESS",
            "result_count": response.result_count,
            "results": [result.model_dump() for result in response.results],
        }

    def citations(
        self,
        query,
        error_code=None,
        top_k=5,
    ) -> list[Citation]:

        result = self.retrieve(
            query,
            top_k=top_k,
            error_code=error_code,
        )

        return [
            Citation(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                version=r["version"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                error_code=r["chunk_metadata"].get("error_code"),
                page=r["chunk_metadata"].get("page"),
                similarity=r["similarity"],
                excerpt=r["content"],
            )
            for r in result["results"]
        ]

    def build_context(
        self,
        query: str,
    ) -> str:

        return "\n\n".join(citation.excerpt for citation in self.citations(query))[
            :6000
        ]
