import unittest

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from app.cache.ttl_cache import TTLCache
from app.cache.rag_cache import RAGCache

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeSearchResult,
)

from app.services.knowledge_search_service import (
    KnowledgeSearchService,
    KnowledgeRevisionChangedError,
)


# -----------------------------------------------------
# Fake clock for deterministic TTL testing
# -----------------------------------------------------

class FakeClock:

    def __init__(self):

        self.now = 0.0

    def __call__(self):

        return self.now

    def advance(self, seconds):

        self.now += seconds


# -----------------------------------------------------
# Generic TTL/LRU cache tests
# -----------------------------------------------------

class TestTTLCache(unittest.TestCase):

    def setUp(self):

        self.clock = FakeClock()

        self.cache = TTLCache(
            max_entries=2,
            ttl_seconds=10,
            clock=self.clock,
        )

    def test_hit_and_miss(self):

        self.assertIsNone(
            self.cache.get("A")
        )

        self.cache.put("A", 100)

        self.assertEqual(
            self.cache.get("A"),
            100,
        )

        stats = self.cache.stats()

        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.misses, 1)
        self.assertEqual(stats.hit_rate, 0.5)

    def test_ttl_expiration(self):

        self.cache.put("A", 100)

        self.clock.advance(5)

        self.assertEqual(
            self.cache.get("A"),
            100,
        )

        # Reading an entry must not extend its TTL.

        self.clock.advance(5)

        self.assertIsNone(
            self.cache.get("A")
        )

        self.assertEqual(
            self.cache.stats().expirations,
            1,
        )

    def test_lru_eviction(self):

        self.cache.put("A", 100)
        self.cache.put("B", 200)

        self.cache.get("A")

        self.cache.put("C", 300)

        self.assertEqual(
            self.cache.get("A"),
            100,
        )

        self.assertIsNone(
            self.cache.get("B")
        )

        self.assertEqual(
            self.cache.get("C"),
            300,
        )

        self.assertEqual(
            self.cache.stats().evictions,
            1,
        )

    def test_expired_entries_removed_before_eviction(self):

        self.cache.put("A", 100)

        self.clock.advance(5)

        self.cache.put("B", 200)

        self.clock.advance(5)

        self.cache.put("C", 300)

        stats = self.cache.stats()

        self.assertEqual(stats.expirations, 1)
        self.assertEqual(stats.evictions, 0)
        self.assertEqual(stats.size, 2)

        self.assertEqual(
            self.cache.get("B"),
            200,
        )

    def test_defensive_copy(self):

        original = [1, 2, 3]

        self.cache.put("A", original)

        original.append(4)

        retrieved = self.cache.get("A")

        retrieved.append(5)

        self.assertEqual(
            self.cache.get("A"),
            [1, 2, 3],
        )

    def test_invalidate_and_clear(self):

        self.cache.put("A", 100)
        self.cache.put("B", 200)

        self.assertTrue(
            self.cache.invalidate("A")
        )

        self.assertFalse(
            self.cache.invalidate("UNKNOWN")
        )

        self.assertIsNone(
            self.cache.get("A")
        )

        self.cache.clear()

        self.assertEqual(
            self.cache.stats().size,
            0,
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            TTLCache(max_entries=0)

        for ttl in [
            0,
            -1,
            float("inf"),
            float("nan"),
        ]:

            with self.subTest(ttl=ttl):

                with self.assertRaises(ValueError):

                    TTLCache(ttl_seconds=ttl)

        with self.assertRaises(ValueError):

            self.cache.put("A", None)

    def test_concurrent_access(self):

        cache = TTLCache(
            max_entries=200,
            ttl_seconds=60,
        )

        def worker(index):

            cache.put(
                f"KEY-{index}",
                index,
            )

            return cache.get(
                f"KEY-{index}"
            )

        with ThreadPoolExecutor(
            max_workers=8
        ) as executor:

            results = list(
                executor.map(
                    worker,
                    range(100),
                )
            )

        self.assertEqual(
            results,
            list(range(100)),
        )

        stats = cache.stats()

        self.assertEqual(stats.size, 100)
        self.assertEqual(stats.hits, 100)
        self.assertEqual(stats.misses, 0)


# -----------------------------------------------------
# RAG cache tests
# -----------------------------------------------------

class TestRAGCache(unittest.TestCase):

    def setUp(self):

        self.cache = RAGCache()

        self.request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="Payment failure",
        )

        self.key = self.cache.build_embedding_key(
            tenant_id="BANK001",
            query="Payment failure",
            provider="ollama",
            model="nomic-embed-text",
            dimensions=3,
        )

    def test_embedding_identity(self):

        self.cache.put_embedding(
            self.key,
            [0.1, 0.2, 0.3],
        )

        different_keys = [

            self.cache.build_embedding_key(
                "BANK002",
                "Payment failure",
                "ollama",
                "nomic-embed-text",
                3,
            ),

            self.cache.build_embedding_key(
                "BANK001",
                "Payment failure",
                "ollama",
                "different-model",
                3,
            ),

            self.cache.build_embedding_key(
                "BANK001",
                "Different query",
                "ollama",
                "nomic-embed-text",
                3,
            ),

            self.cache.build_embedding_key(
                "BANK001",
                "Payment failure",
                "different-provider",
                "nomic-embed-text",
                3,
            ),
        ]

        self.assertEqual(
            self.cache.get_embedding(self.key),
            [0.1, 0.2, 0.3],
        )

        for key in different_keys:

            self.assertIsNone(
                self.cache.get_embedding(key)
            )

    def test_embedding_validation(self):

        with self.assertRaises(ValueError):

            self.cache.put_embedding(
                self.key,
                [0.1, 0.2],
            )

        with self.assertRaises(ValueError):

            self.cache.put_embedding(
                self.key,
                [
                    0.1,
                    float("nan"),
                    0.3,
                ],
            )

    def test_metadata_changes_retrieval_key(self):

        key1 = self.cache.build_retrieval_key(
            self.request,
            self.key,
            "REV-1",
        )

        changed_request = self.request.model_copy(
            update={
                "error_code": "INSUFFICIENT_FUNDS",
            }
        )

        key2 = self.cache.build_retrieval_key(
            changed_request,
            self.key,
            "REV-1",
        )

        self.assertNotEqual(
            key1,
            key2,
        )

    def test_revision_and_reranker_identity(self):

        key1 = self.cache.build_retrieval_key(
            self.request,
            self.key,
            "REV-1",
        )

        key2 = self.cache.build_retrieval_key(
            self.request,
            self.key,
            "REV-2",
        )

        key3 = self.cache.build_retrieval_key(
            self.request,
            self.key,
            "REV-1",
            reranker_model="different-reranker",
        )

        self.assertNotEqual(key1, key2)
        self.assertNotEqual(key1, key3)

    def test_retrieval_key_rejects_mismatch(self):

        wrong_tenant = self.request.model_copy(
            update={
                "tenant_id": "BANK002",
            }
        )

        with self.assertRaises(ValueError):

            self.cache.build_retrieval_key(
                wrong_tenant,
                self.key,
                "REV-1",
            )

        wrong_query = self.request.model_copy(
            update={
                "query": "Different query",
            }
        )

        with self.assertRaises(ValueError):

            self.cache.build_retrieval_key(
                wrong_query,
                self.key,
                "REV-1",
            )

    def test_retrieval_response_protection(self):

        key = self.cache.build_retrieval_key(
            self.request,
            self.key,
            "REV-1",
        )

        response = KnowledgeSearchResponse(
            query=self.request.query,
            tenant_id=self.request.tenant_id,
            embedding_model="nomic-embed-text",
            result_count=0,
            results=[],
        )

        self.cache.put_retrieval(
            key,
            response,
        )

        retrieved = self.cache.get_retrieval(
            key
        )

        retrieved.result_count = 999

        self.assertEqual(
            self.cache.get_retrieval(key).result_count,
            0,
        )

        wrong_response = response.model_copy(
            update={
                "tenant_id": "BANK002",
            }
        )

        with self.assertRaises(ValueError):

            self.cache.put_retrieval(
                key,
                wrong_response,
            )


# -----------------------------------------------------
# Fake embedding client
# -----------------------------------------------------

class FakeEmbeddingClient:

    def __init__(self):

        self.calls = []

        self.settings = SimpleNamespace(
            embedding_provider="ollama",
            embedding_model="nomic-embed-text",
        )

    def embed_query(self, query):

        self.calls.append(query)

        return [0.1] * 768


# -----------------------------------------------------
# Fake knowledge repository
# -----------------------------------------------------

class FakeRepository:

    def __init__(self):

        self.revision = "REV-1"
        self.version = 1

        self.revision_values = []

        self.search_calls = []
        self.revision_calls = []

        self.fail_revision = False
        self.fail_search = False
        self.empty_results = False

    def get_document_revision(
        self,
        tenant_id,
    ):

        self.revision_calls.append(
            tenant_id
        )

        if self.fail_revision:

            raise RuntimeError(
                "Revision temporarily unavailable"
            )

        if self.revision_values:

            return self.revision_values.pop(0)

        return self.revision

    def search(
        self,
        request,
        vector,
        provider,
        model,
        **kwargs,
    ):

        self.search_calls.append(
            (request, kwargs)
        )

        if self.fail_search:

            raise RuntimeError(
                "Search temporarily unavailable"
            )

        if self.empty_results:

            return []

        return [
            KnowledgeSearchResult(
                chunk_id=self.version,
                document_id="SOP-PAY-001",
                version=self.version,
                source=(
                    f"payment-sop-v{self.version}.txt"
                ),
                chunk_index=0,
                content="Verify payment state.",
                similarity=0.8,
                chunk_metadata={
                    "tenant_id": request.tenant_id,
                    "error_code": request.error_code,
                },
            )
        ]


# -----------------------------------------------------
# Fake cross-encoder reranker
# -----------------------------------------------------

class FakeCrossEncoder:

    model_id = "fake-cross-encoder"

    def __init__(self):

        self.calls = []

    def rerank(
        self,
        query,
        candidates,
        top_k,
    ):

        self.calls.append(query)

        return [
            candidate.model_copy(
                update={
                    "rerank_score": 5.0,
                }
            )

            for candidate in candidates[:top_k]
        ]


# -----------------------------------------------------
# KnowledgeSearchService cache tests
# -----------------------------------------------------

class TestKnowledgeSearchCache(unittest.TestCase):

    def setUp(self):

        self.repository = FakeRepository()

        self.embedding = FakeEmbeddingClient()

        self.reranker = FakeCrossEncoder()

        self.service = KnowledgeSearchService(
            repository=None,
            embedding_client=self.embedding,
            metadata_repository=self.repository,
            cross_encoder=self.reranker,
        )

        self.request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="Payment failure",
        )

    def test_repeated_search_uses_retrieval_cache(self):

        first = self.service.search(
            self.request
        )

        second = self.service.search(
            self.request
        )

        self.assertEqual(first, second)

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            1,
        )

        stats = self.service.cache_stats()

        self.assertEqual(
            stats["retrieval"]["hits"],
            1,
        )

    def test_different_filters_reuse_embedding(self):

        self.service.search(
            self.request
        )

        changed = self.request.model_copy(
            update={
                "error_code": "INSUFFICIENT_FUNDS",
            }
        )

        result = self.service.search(
            changed
        )

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

        self.assertEqual(
            result.results[0].chunk_metadata["error_code"],
            "INSUFFICIENT_FUNDS",
        )

        self.assertEqual(
            self.service.cache_stats()["embedding"]["hits"],
            1,
        )

    def test_document_revision_invalidation(self):

        first = self.service.search(
            self.request
        )

        self.repository.revision = "REV-2"
        self.repository.version = 2

        second = self.service.search(
            self.request
        )

        self.assertEqual(
            first.results[0].version,
            1,
        )

        self.assertEqual(
            second.results[0].version,
            2,
        )

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

    def test_cache_bypass(self):

        self.service.search(
            self.request
        )

        before = self.service.cache_stats()

        self.service.search(
            self.request,
            use_cache=False,
        )

        after = self.service.cache_stats()

        self.assertEqual(
            before,
            after,
        )

        self.assertEqual(
            len(self.embedding.calls),
            2,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

    def test_globally_disabled_cache(self):

        self.service.cache_enabled = False

        self.service.search(self.request)
        self.service.search(self.request)

        self.assertEqual(
            len(self.embedding.calls),
            2,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

        self.assertEqual(
            self.repository.revision_calls,
            [],
        )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["size"],
            0,
        )

    def test_revision_unavailable_bypasses_cache(self):

        self.service.search(
            self.request
        )

        self.repository.fail_revision = True
        self.repository.version = 2

        result = self.service.search(
            self.request
        )

        self.assertEqual(
            result.results[0].version,
            2,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["hits"],
            0,
        )

    def test_revision_changes_during_search(self):

        self.repository.revision_values = [
            "REV-1",
            "REV-2",
            "REV-2",
            "REV-2",
        ]

        self.repository.revision = "REV-2"

        self.service.search(
            self.request
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["size"],
            1,
        )

        # Subsequent search should reuse the
        # successfully verified second revision.

        self.service.search(
            self.request
        )

        self.assertEqual(
            len(self.repository.search_calls),
            2,
        )

    def test_repeated_revision_changes_fail(self):

        self.repository.revision_values = [
            "REV-1",
            "REV-2",
            "REV-2",
            "REV-3",
        ]

        with self.assertRaises(
            KnowledgeRevisionChangedError
        ):

            self.service.search(
                self.request
            )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["size"],
            0,
        )

    def test_failed_search_not_cached(self):

        self.repository.fail_search = True

        with self.assertRaises(RuntimeError):

            self.service.search(
                self.request
            )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["size"],
            0,
        )

        self.repository.fail_search = False

        result = self.service.search(
            self.request
        )

        self.assertEqual(
            result.result_count,
            1,
        )

        self.assertEqual(
            len(self.embedding.calls),
            1,
        )

    def test_cross_encoder_results_cached(self):

        request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="Payment reversal",
            search_mode="hybrid",
            rerank=True,
            reranker="cross_encoder",
        )

        first = self.service.search(
            request
        )

        second = self.service.search(
            request
        )

        self.assertEqual(
            first,
            second,
        )

        self.assertEqual(
            len(self.reranker.calls),
            1,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            1,
        )

        self.assertEqual(
            second.results[0].rerank_score,
            5.0,
        )

    def test_revision_after_search_unavailable(self):

        self.repository.revision_values = [
            "REV-1",
            None,
        ]

        result = self.service.search(
            self.request
        )

        self.assertEqual(
            result.result_count,
            1,
        )

        self.assertEqual(
            self.service.cache_stats()["retrieval"]["size"],
            0,
        )

    def test_empty_search_results_cached(self):

        self.repository.empty_results = True

        first = self.service.search(
            self.request
        )

        second = self.service.search(
            self.request
        )

        self.assertEqual(
            first.result_count,
            0,
        )

        self.assertEqual(
            first,
            second,
        )

        self.assertEqual(
            len(self.repository.search_calls),
            1,
        )


if __name__ == "__main__":

    unittest.main()