import hashlib
import json
import math

from dataclasses import asdict, dataclass
from typing import Sequence

from app.cache.ttl_cache import TTLCache

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)


def sha256_text(value: str) -> str:

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class EmbeddingCacheKey:

    tenant_id: str

    provider: str
    model: str

    dimensions: int

    query_hash: str

    model_namespace: str = "default"


@dataclass(frozen=True)
class RetrievalCacheKey:

    embedding_key: EmbeddingCacheKey

    request_hash: str

    document_revision: str

    reranker_model: str | None = None


class RAGCache:

    def __init__(
        self,
        embedding_max_entries: int = 500,
        embedding_ttl_seconds: float = 600,
        retrieval_max_entries: int = 100,
        retrieval_ttl_seconds: float = 120,
    ):

        self.embedding_cache = TTLCache[
            EmbeddingCacheKey,
            tuple[float, ...],
        ](
            max_entries=embedding_max_entries,
            ttl_seconds=embedding_ttl_seconds,
        )

        self.retrieval_cache = TTLCache[
            RetrievalCacheKey,
            KnowledgeSearchResponse,
        ](
            max_entries=retrieval_max_entries,
            ttl_seconds=retrieval_ttl_seconds,
        )

    @staticmethod
    def build_embedding_key(
        tenant_id: str,
        query: str,
        provider: str,
        model: str,
        dimensions: int = 768,
        model_namespace: str = "default",
    ) -> EmbeddingCacheKey:

        if dimensions <= 0:

            raise ValueError(
                "Embedding dimensions must be positive"
            )

        return EmbeddingCacheKey(
            tenant_id=tenant_id,
            provider=provider,
            model=model,
            dimensions=dimensions,
            query_hash=sha256_text(query),
            model_namespace=model_namespace,
        )

    @staticmethod
    def build_retrieval_key(
        request: KnowledgeSearchRequest,
        embedding_key: EmbeddingCacheKey,
        document_revision: str,
        reranker_model: str | None = None,
    ) -> RetrievalCacheKey:

        if not document_revision:

            raise ValueError(
                "Document revision is required"
            )

        if request.tenant_id != embedding_key.tenant_id:

            raise ValueError(
                "Cache tenant mismatch"
            )

        if (
            sha256_text(request.query)
            != embedding_key.query_hash
        ):

            raise ValueError(
                "Embedding query mismatch"
            )

        # All request properties contribute
        # to the retrieval cache identity.

        serialized_request = json.dumps(
            request.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        return RetrievalCacheKey(
            embedding_key=embedding_key,
            request_hash=sha256_text(
                serialized_request
            ),
            document_revision=document_revision,
            reranker_model=reranker_model,
        )

    def get_embedding(
        self,
        key: EmbeddingCacheKey,
    ) -> list[float] | None:

        vector = self.embedding_cache.get(key)

        if vector is None:

            return None

        return list(vector)

    def put_embedding(
        self,
        key: EmbeddingCacheKey,
        vector: Sequence[float],
    ) -> None:

        values = tuple(
            float(value)
            for value in vector
        )

        if len(values) != key.dimensions:

            raise ValueError(
                f"Expected {key.dimensions} embedding dimensions, "
                f"received {len(values)}"
            )

        if not all(
            math.isfinite(value)
            for value in values
        ):

            raise ValueError(
                "Embedding contains invalid numeric values"
            )

        self.embedding_cache.put(
            key,
            values,
        )

    def get_retrieval(
        self,
        key: RetrievalCacheKey,
    ) -> KnowledgeSearchResponse | None:

        return self.retrieval_cache.get(key)

    def put_retrieval(
        self,
        key: RetrievalCacheKey,
        response: KnowledgeSearchResponse,
    ) -> None:

        embedding_key = key.embedding_key

        if response.tenant_id != embedding_key.tenant_id:

            raise ValueError(
                "Retrieval response tenant mismatch"
            )

        if response.embedding_model != embedding_key.model:

            raise ValueError(
                "Retrieval response model mismatch"
            )

        if (
            sha256_text(response.query)
            != embedding_key.query_hash
        ):

            raise ValueError(
                "Retrieval response query mismatch"
            )

        self.retrieval_cache.put(
            key,
            response,
        )

    def clear_embeddings(self) -> None:

        self.embedding_cache.clear()

    def clear_retrievals(self) -> None:

        self.retrieval_cache.clear()

    def clear_all(self) -> None:

        self.clear_embeddings()

        self.clear_retrievals()

    def stats(self) -> dict:

        embedding_stats = (
            self.embedding_cache.stats()
        )

        retrieval_stats = (
            self.retrieval_cache.stats()
        )

        return {
            "embedding": {
                **asdict(embedding_stats),
                "hit_rate": round(
                    embedding_stats.hit_rate,
                    4,
                ),
            },
            "retrieval": {
                **asdict(retrieval_stats),
                "hit_rate": round(
                    retrieval_stats.hit_rate,
                    4,
                ),
            },
        }