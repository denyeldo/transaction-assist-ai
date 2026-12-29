import unittest

from pydantic import ValidationError

from app.rag.hybrid_ranker import (
    RankedCandidate,
    fuse_rankings,
    keyword_query,
    rerank_candidates,
)

from app.schemas.knowledge import KnowledgeSearchRequest

from evaluation.compare_retrieval import ndcg_at_k


class TestRanker(unittest.TestCase):

    def test_rrf(self):

        result = fuse_rankings(
            [1, 2, 3],
            [2, 4, 1],
        )

        self.assertEqual(
            [c.chunk_id for c in result],
            [2, 1, 4, 3],
        )

        self.assertAlmostEqual(
            result[0].ranking_score,
            1 / 61 + 1 / 62,
        )

    def test_single_branch(self):

        result = fuse_rankings(
            [3, 1, 2],
            [],
        )

        self.assertEqual(
            [c.chunk_id for c in result],
            [3, 1, 2],
        )

    def test_duplicates(self):

        result = fuse_rankings(
            [1, 1, 2],
            [1, 1],
        )

        self.assertEqual(len(result), 2)

        self.assertAlmostEqual(
            result[0].ranking_score,
            2 / 61,
        )

        self.assertEqual(
            result[1].vector_rank,
            2,
        )

    def test_empty(self):

        self.assertEqual(
            fuse_rankings([], []),
            [],
        )

        self.assertEqual(
            rerank_candidates([], "payment", {}),
            [],
        )

    def test_constant_validation(self):

        with self.assertRaises(ValueError):

            fuse_rankings(
                [1],
                [],
                constant=0,
            )

    def test_ties(self):

        result = fuse_rankings(
            [2],
            [1],
        )

        self.assertEqual(
            [c.chunk_id for c in result],
            [1, 2],
        )

    def test_keyword_query(self):

        self.assertEqual(
            keyword_query(
                "How can I check FX_BOOKING_TIMEOUT?"
            ),
            "check OR fx OR booking OR timeout",
        )

        self.assertIsNone(
            keyword_query("How can I?")
        )

    def test_reranking(self):

        candidates = [
            RankedCandidate(1, 0.03),
            RankedCandidate(2, 0.02),
        ]

        contents = {
            1: "Account balance",
            2: "Payment reversal procedure",
        }

        ranked = rerank_candidates(
            candidates,
            "payment reversal",
            contents,
        )

        self.assertEqual(
            ranked[0].chunk_id,
            2,
        )

        self.assertGreater(
            ranked[0].rerank_score,
            ranked[1].rerank_score,
        )

        self.assertEqual(
            ranked[0].ranking_score,
            0.02,
        )

    def test_empty_query_terms(self):

        result = rerank_candidates(
            fuse_rankings([1, 2], []),
            "how can I",
            {
                1: "A",
                2: "B",
            },
        )

        self.assertEqual(
            [c.chunk_id for c in result],
            [1, 2],
        )


class TestSchema(unittest.TestCase):

    def test_default(self):

        request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="payment",
        )

        self.assertEqual(
            request.search_mode,
            "vector",
        )

        self.assertFalse(
            request.rerank
        )

    def test_hybrid(self):

        request = KnowledgeSearchRequest(
            tenant_id="BANK001",
            query="payment",
            search_mode="hybrid",
            rerank=True,
        )

        self.assertTrue(
            request.rerank
        )

    def test_invalid_requests(self):

        for fields in (
            {"candidate_k": 2},
            {"rerank": True},
            {"search_mode": "invalid"},
            {"version": 2},
            {"search_typo": "hybrid"},
        ):

            with self.subTest(
                fields=fields
            ), self.assertRaises(ValidationError):

                KnowledgeSearchRequest(
                    tenant_id="BANK001",
                    query="payment",
                    **fields,
                )


class TestNDCG(unittest.TestCase):

    def test_perfect(self):

        self.assertAlmostEqual(
            ndcg_at_k(
                ["a", "b"],
                {"a", "b"},
                2,
            ),
            1.0,
        )

    def test_rank_order(self):

        self.assertGreater(
            ndcg_at_k(
                ["a", "x"],
                {"a"},
                2,
            ),
            ndcg_at_k(
                ["x", "a"],
                {"a"},
                2,
            ),
        )

    def test_duplicate_and_empty(self):

        self.assertAlmostEqual(
            ndcg_at_k(
                ["a", "a"],
                {"a"},
                2,
            ),
            1.0,
        )

        self.assertIsNone(
            ndcg_at_k([], set(), 2)
        )

        self.assertEqual(
            ndcg_at_k([], {"a"}, 2),
            0.0,
        )


if __name__ == "__main__":

    unittest.main()