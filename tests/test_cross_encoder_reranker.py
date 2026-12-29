import unittest

from types import SimpleNamespace
from pydantic import ValidationError

from app.rag.cross_encoder_reranker import (
    CrossEncoderReranker,
    RerankerUnavailableError,
)

from app.services.knowledge_search_service import (
    KnowledgeSearchService,
)

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
    KnowledgeSearchResult,
)


class FakeModel:

    def __init__(self, scores):

        self.scores = scores
        self.calls = []

    def predict(self, pairs, **kwargs):

        self.calls.append(
            (pairs, kwargs)
        )

        return self.scores


def candidate(
    chunk_id,
    content,
    ranking_score,
):

    return KnowledgeSearchResult(
        chunk_id=chunk_id,
        document_id="SOP-TEST-001",
        version=1,
        source="test.txt",
        chunk_index=chunk_id,
        content=content,
        similarity=0.6,
        ranking_score=ranking_score,
        chunk_metadata={
            "tenant_id": "BANK001"
        },
    )


class TestCrossEncoder(unittest.TestCase):

    def setUp(self):

        self.rows = [
            candidate(
                16,
                "Insufficient funds",
                0.032,
            ),
            candidate(
                24,
                "Reverse a transaction using a compensating entry",
                0.031,
            ),
        ]

    def test_reorder_preserves_evidence(self):

        model = FakeModel([-3.0, 7.0])

        reranker = CrossEncoderReranker(
            lambda: model
        )

        results = reranker.rerank(
            "Payment reversal",
            self.rows,
            1,
        )

        self.assertEqual(
            [row.chunk_id for row in results],
            [24],
        )

        self.assertEqual(
            results[0].rerank_score,
            7.0,
        )

        self.assertEqual(
            results[0].content,
            self.rows[1].content,
        )

        self.assertEqual(
            results[0].chunk_metadata,
            self.rows[1].chunk_metadata,
        )

        self.assertEqual(
            results[0].ranking_score,
            0.031,
        )

        self.assertIsNone(
            self.rows[1].rerank_score
        )

        self.assertEqual(
            model.calls[0][0][1],
            (
                "Payment reversal",
                self.rows[1].content,
            ),
        )

        self.assertEqual(
            model.calls[0][1]["batch_size"],
            8,
        )

    def test_load_once(self):

        model = FakeModel([0.0, 1.0])

        loads = []

        def loader():

            loads.append(True)

            return model

        reranker = CrossEncoderReranker(loader)

        reranker.rerank("query", self.rows, 2)
        reranker.rerank("query", self.rows, 2)

        self.assertEqual(len(loads), 1)
        self.assertEqual(len(model.calls), 2)

    def test_empty_does_not_load(self):

        def loader():

            self.fail(
                "Should not load a model for empty results"
            )

        self.assertEqual(
            CrossEncoderReranker(loader).rerank(
                "q",
                [],
                5,
            ),
            [],
        )

    def test_stable_tie(self):

        reranker = CrossEncoderReranker(
            lambda: FakeModel([1.0, 1.0])
        )

        result = reranker.rerank(
            "q",
            self.rows,
            2,
        )

        self.assertEqual(
            [row.chunk_id for row in result],
            [16, 24],
        )

    def test_invalid_scores(self):

        for scores in (
            [1.0],
            [float("nan"), 1.0],
            [float("inf"), 1.0],
        ):

            with self.subTest(
                scores=scores
            ), self.assertRaises(RerankerUnavailableError):

                CrossEncoderReranker(
                    lambda: FakeModel(scores)
                ).rerank(
                    "q",
                    self.rows,
                    2,
                )

    def test_model_failure(self):

        def loader():

            raise OSError("model missing")

        with self.assertRaises(RerankerUnavailableError):

            CrossEncoderReranker(loader).rerank(
                "q",
                self.rows,
                2,
            )

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            CrossEncoderReranker().rerank(
                "q",
                self.rows,
                0,
            )


class TestRerankerSchema(unittest.TestCase):

    def test_default(self):

        request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="payment",
        )

        self.assertEqual(
            request.search_mode,
            "vector",
        )

        self.assertEqual(
            request.reranker,
            "heuristic",
        )

        self.assertFalse(request.rerank)

    def test_cross_encoder(self):

        request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="payment",
            search_mode="hybrid",
            rerank=True,
            reranker="cross_encoder",
        )

        self.assertEqual(
            request.reranker,
            "cross_encoder",
        )

    def test_invalid(self):

        for fields in (
            {
                "search_mode": "hybrid",
                "reranker": "cross_encoder",
            },
            {
                "search_mode": "vector",
                "rerank": True,
                "reranker": "cross_encoder",
            },
            {
                "reranker": "unknown",
            },
        ):

            with self.subTest(
                fields=fields
            ), self.assertRaises(ValidationError):

                KnowledgeSearchRequest(
                    tenant_id="BANK001",
                    query="payment",
                    **fields,
                )


class TestSearchService(unittest.TestCase):

    def make_service(self, rows):

        calls = []

        def search(
            request,
            vector,
            provider,
            model,
            **kwargs,
        ):

            calls.append(
                (request, kwargs)
            )

            return (
                rows
                if kwargs.get("return_candidates")
                else rows[:request.top_k]
            )

        repo = SimpleNamespace(
            search=search
        )

        embedding = SimpleNamespace(
            settings=SimpleNamespace(
                embedding_provider="ollama",
                embedding_model="nomic-embed-text",
            ),
            embed_query=lambda query: [0.1] * 768,
        )

        model = FakeModel([-3.0, 7.0])

        reranker = CrossEncoderReranker(
            lambda: model
        )

        service = KnowledgeSearchService(
            None,
            embedding,
            cross_encoder=reranker,
            metadata_repository=repo,
        )

        return service, calls, model

    def test_cross_encoder_retrieves_before_top_k(self):

        service, calls, model = self.make_service([
            candidate(
                16,
                "Insufficient funds",
                0.032,
            ),
            candidate(
                24,
                "Reversal procedure",
                0.031,
            ),
        ])

        response = service.search(
            KnowledgeSearchRequest(
                tenant_id="BANK001",
                query="Payment reversal",
                top_k=1,
                search_mode="hybrid",
                rerank=True,
                reranker="cross_encoder",
            )
        )

        first_stage, kwargs = calls[0]

        self.assertFalse(first_stage.rerank)

        self.assertTrue(
            kwargs["return_candidates"]
        )

        self.assertEqual(
            response.rerank_candidate_count,
            2,
        )

        self.assertEqual(
            response.result_count,
            1,
        )

        self.assertEqual(
            response.results[0].chunk_id,
            24,
        )

        self.assertEqual(
            response.reranker,
            "cross_encoder",
        )

        self.assertEqual(
            response.reranker_model,
            service.cross_encoder.model_id,
        )

    def test_default_bypasses_model(self):

        service, calls, model = self.make_service([
            candidate(16, "Payment", 0.032),
        ])

        response = service.search(
            KnowledgeSearchRequest(
                tenant_id="BANK001",
                query="Payment",
            )
        )

        self.assertEqual(calls[0][1], {})
        self.assertEqual(model.calls, [])
        self.assertIsNone(response.reranker)
        self.assertFalse(response.reranked)

    def test_empty_candidates(self):

        service, calls, model = self.make_service([])

        response = service.search(
            KnowledgeSearchRequest(
                tenant_id="BANK999",
                query="Payment",
                search_mode="hybrid",
                rerank=True,
                reranker="cross_encoder",
            )
        )

        self.assertEqual(
            response.rerank_candidate_count,
            0,
        )

        self.assertEqual(
            response.results,
            [],
        )

        self.assertEqual(
            model.calls,
            [],
        )


if __name__ == "__main__":

    unittest.main()