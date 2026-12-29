import logging
import math

from app.cache.rag_cache import RAGCache

from app.rag.cross_encoder_reranker import (
    CrossEncoderReranker,
)

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)


logger = logging.getLogger(__name__)


class KnowledgeRevisionChangedError(RuntimeError):

    pass


class KnowledgeSearchService:

    EMBEDDING_DIMENSIONS = 768

    MAX_REVISION_ATTEMPTS = 2

    def __init__(
        self,
        repository,
        embedding_client,
        *,
        cross_encoder=None,
        metadata_repository=None,
        cache=None,
        cache_enabled: bool = True,
        embedding_namespace: str = "default",
    ):

        # Preserve compatibility with existing main.py.

        if metadata_repository is None:

            from app.repositories.metadata_knowledge_repository import (
                MetadataKnowledgeRepository,
            )

            metadata_repository = (
                MetadataKnowledgeRepository()
            )

        self.repository = metadata_repository

        self.embedding_client = embedding_client

        self.cross_encoder = (
            cross_encoder

            if cross_encoder is not None

            else CrossEncoderReranker()
        )

        self.cache = (
            cache

            if cache is not None

            else RAGCache()
        )

        self.cache_enabled = cache_enabled

        self.embedding_namespace = (
            embedding_namespace
        )

    # -------------------------------------------------
    # Document revision
    # -------------------------------------------------

    def _document_revision(
        self,
        tenant_id: str,
    ) -> str | None:

        revision_loader = getattr(
            self.repository,
            "get_document_revision",
            None,
        )

        if not callable(revision_loader):

            return None

        try:

            revision = revision_loader(
                tenant_id
            )

            if not isinstance(
                revision,
                str,
            ) or not revision:

                return None

            return revision

        except Exception:

            logger.warning(
                "Document revision unavailable. "
                "Retrieval cache will be bypassed."
            )

            return None

    # -------------------------------------------------
    # Retrieve or generate embedding
    # -------------------------------------------------

    def _get_embedding(
        self,
        query: str,
        embedding_key,
        use_cache: bool,
    ) -> list[float]:

        if use_cache:

            cached_vector = (
                self.cache.get_embedding(
                    embedding_key
                )
            )

            if cached_vector is not None:

                return cached_vector

        # Cache miss or caching disabled.

        raw_vector = (
            self.embedding_client.embed_query(
                query
            )
        )

        vector = [
            float(value)
            for value in raw_vector
        ]

        if len(vector) != self.EMBEDDING_DIMENSIONS:

            raise ValueError(
                f"Expected {self.EMBEDDING_DIMENSIONS} "
                "embedding dimensions"
            )

        if not all(
            math.isfinite(value)
            for value in vector
        ):

            raise ValueError(
                "Embedding contains invalid numeric values"
            )

        if use_cache:

            self.cache.put_embedding(
                embedding_key,
                vector,
            )

        return vector

    # -------------------------------------------------
    # Main knowledge search method
    # -------------------------------------------------

    def search(
        self,
        request: KnowledgeSearchRequest,
        *,
        use_cache: bool = True,
    ) -> KnowledgeSearchResponse:

        settings = self.embedding_client.settings

        caching = (
            self.cache_enabled
            and use_cache
        )

        embedding_key = (
            self.cache.build_embedding_key(
                tenant_id=request.tenant_id,
                query=request.query,
                provider=settings.embedding_provider,
                model=settings.embedding_model,
                dimensions=self.EMBEDDING_DIMENSIONS,
                model_namespace=self.embedding_namespace,
            )
        )

        use_cross_encoder = (
            request.rerank
            and request.reranker == "cross_encoder"
        )

        reranker_model = (
            self.cross_encoder.model_id

            if use_cross_encoder

            else None
        )

        # ---------------------------------------------
        # Caching disabled
        # ---------------------------------------------

        if not caching:

            vector = self._get_embedding(
                query=request.query,
                embedding_key=embedding_key,
                use_cache=False,
            )

            return self._execute_search(
                request,
                vector,
            )

        # Reuse the local embedding if a document
        # version changes during retrieval.

        vector = None

        # ---------------------------------------------
        # Revision-aware retrieval caching
        # ---------------------------------------------

        for _ in range(
            self.MAX_REVISION_ATTEMPTS
        ):

            revision_before = (
                self._document_revision(
                    request.tenant_id
                )
            )

            # If revision cannot be verified,
            # bypass retrieval cache completely.
            # Embedding cache remains safe to use.

            if revision_before is None:

                if vector is None:

                    vector = self._get_embedding(
                        query=request.query,
                        embedding_key=embedding_key,
                        use_cache=True,
                    )

                return self._execute_search(
                    request,
                    vector,
                )

            retrieval_key = (
                self.cache.build_retrieval_key(
                    request=request,
                    embedding_key=embedding_key,
                    document_revision=revision_before,
                    reranker_model=reranker_model,
                )
            )

            # -----------------------------------------
            # Retrieval cache lookup
            # -----------------------------------------

            cached_response = (
                self.cache.get_retrieval(
                    retrieval_key
                )
            )

            if cached_response is not None:

                return cached_response

            # -----------------------------------------
            # Embedding cache lookup
            # -----------------------------------------

            if vector is None:

                vector = self._get_embedding(
                    query=request.query,
                    embedding_key=embedding_key,
                    use_cache=True,
                )

            # -----------------------------------------
            # Execute the actual RAG search
            # -----------------------------------------

            response = self._execute_search(
                request,
                vector,
            )

            # Check whether knowledge documents
            # changed during retrieval or reranking.

            revision_after = (
                self._document_revision(
                    request.tenant_id
                )
            )

            # Fresh retrieval succeeded but revision
            # verification failed. Do not cache it.

            if revision_after is None:

                return response

            if revision_before == revision_after:

                self.cache.put_retrieval(
                    retrieval_key,
                    response,
                )

                return response

            # A concurrent ingestion changed the
            # knowledge base. Retry with a fresh revision.

            logger.info(
                "Knowledge revision changed during retrieval. "
                "Repeating search."
            )

        # Documents continued to change during search.
        # Do not cache or return results known to have
        # been retrieved across a revision change.

        raise KnowledgeRevisionChangedError(
            "Knowledge base changed during retrieval. "
            "Please repeat the search."
        )

    # -------------------------------------------------
    # Existing RAG retrieval logic
    # -------------------------------------------------

    def _execute_search(
        self,
        request: KnowledgeSearchRequest,
        vector,
    ) -> KnowledgeSearchResponse:

        settings = self.embedding_client.settings

        use_cross_encoder = (
            request.rerank
            and request.reranker == "cross_encoder"
        )

        model_id = None

        candidate_count = None

        # ---------------------------------------------
        # Cross-encoder reranking
        # ---------------------------------------------

        if use_cross_encoder:

            first_stage = request.model_copy(
                update={
                    "rerank": False,
                    "reranker": "heuristic",
                }
            )

            candidates = self.repository.search(
                first_stage,
                vector,
                settings.embedding_provider,
                settings.embedding_model,
                return_candidates=True,
            )

            candidate_count = len(candidates)

            model_id = (
                self.cross_encoder.model_id
            )

            results = self.cross_encoder.rerank(
                request.query,
                candidates,
                request.top_k,
            )

        # ---------------------------------------------
        # Vector, keyword or hybrid search
        # ---------------------------------------------

        else:

            results = self.repository.search(
                request,
                vector,
                settings.embedding_provider,
                settings.embedding_model,
            )

        return KnowledgeSearchResponse(
            query=request.query,
            tenant_id=request.tenant_id,

            embedding_model=(
                settings.embedding_model
            ),

            result_count=len(results),
            results=results,

            search_mode=request.search_mode,

            reranked=request.rerank,

            reranker=(
                request.reranker

                if request.rerank

                else None
            ),

            reranker_model=model_id,

            rerank_candidate_count=(
                candidate_count
            ),
        )

    # -------------------------------------------------
    # Cache management
    # -------------------------------------------------

    def cache_stats(self) -> dict:

        return {
            "enabled": self.cache_enabled,
            **self.cache.stats(),
        }

    def clear_cache(self) -> None:

        self.cache.clear_all()