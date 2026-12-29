import unittest

from evaluation.datasets import (
    PAYMENT,
    RetrievalCase,
    CHAT_CASES,
)

from evaluation.metrics import (
    retrieval_metrics,
    citation_metrics,
)

from evaluation.runner import (
    evaluate_retrieval,
    evaluate_chat,
    safe_evaluate,
    summarize,
)

A = ("SOP-PAY-001", 3, 1)
B = ("SOP-PAY-001", 3, 2)
C = ("SOP-FX-001", 2, 1)


def row(key, chunk_id):

    doc, version, index = key

    return {
        "document_id": doc,
        "version": version,
        "chunk_index": index,
        "chunk_id": chunk_id,
        "source": "payment-sop-v3.txt",
        "similarity": 0.8,
        "content": f"Example evidence {chunk_id}",
        "chunk_metadata": {
            "error_code": "INSUFFICIENT_FUNDS",
            "tenant_id": "BANK001",
            "identity_validated": True,
            "metadata_revision": 1,
        },
    }


def source(result):

    return {
        "document_id": result["document_id"],
        "version": result["version"],
        "chunk_index": result["chunk_index"],
        "chunk_id": result["chunk_id"],
        "source": result["source"],
        "error_code": result["chunk_metadata"]["error_code"],
        "page": None,
        "excerpt": result["content"],
    }


class FakeClient:

    def __init__(self, *responses):

        self.responses = iter(responses)

    def post(self, path, payload):

        return next(self.responses), 10.0


class TestMetrics(unittest.TestCase):

    def test_precision_recall_rank(self):

        metrics = retrieval_metrics(
            [C, A, B],
            PAYMENT,
            5,
        )

        self.assertAlmostEqual(
            metrics["precision_at_k"],
            0.4,
        )

        self.assertAlmostEqual(
            metrics["returned_precision"],
            2 / 3,
        )

        self.assertEqual(
            metrics["recall_at_k"],
            1.0,
        )

        self.assertEqual(
            metrics["reciprocal_rank"],
            0.5,
        )

    def test_truncated_list(self):

        metrics = retrieval_metrics(
            [A, B],
            PAYMENT,
            1,
        )

        self.assertEqual(
            metrics["recall_at_k"],
            0.5,
        )

        self.assertEqual(
            metrics["precision_at_k"],
            1.0,
        )

    def test_duplicate_chunks_not_double_counted(self):

        metrics = retrieval_metrics(
            [A, A],
            PAYMENT,
            2,
        )

        self.assertEqual(
            metrics["recall_at_k"],
            0.5,
        )

        self.assertEqual(
            metrics["returned_precision"],
            0.5,
        )

    def test_empty_gold(self):

        result = retrieval_metrics(
            [],
            frozenset(),
            5,
        )

        self.assertIsNone(result["recall_at_k"])

    def test_no_retrieval(self):

        result = retrieval_metrics(
            [],
            PAYMENT,
            5,
        )

        self.assertEqual(
            result["recall_at_k"],
            0,
        )

        self.assertEqual(
            result["reciprocal_rank"],
            0,
        )

    def test_fabricated_citation(self):

        candidate = row(A, 15)

        citation = source(candidate)

        citation["version"] = 999

        metrics = citation_metrics(
            [citation],
            [candidate],
            PAYMENT,
            "[15] Example evidence 15",
        )

        self.assertEqual(
            metrics["citation_provenance"],
            0.0,
        )

    def test_exact_citation(self):

        candidate = row(A, 15)

        metrics = citation_metrics(
            [source(candidate)],
            [candidate],
            PAYMENT,
            "[15] Example evidence 15",
        )

        self.assertEqual(
            metrics["citation_provenance"],
            1.0,
        )

        self.assertEqual(
            metrics["citation_coverage"],
            0.5,
        )

    def test_changed_excerpt(self):

        candidate = row(A, 15)

        citation = source(candidate)

        citation["excerpt"] = "Invented procedure"

        metrics = citation_metrics(
            [citation],
            [candidate],
            PAYMENT,
            "[15] Invented procedure",
        )

        self.assertEqual(
            metrics["citation_provenance"],
            0.0,
        )


class TestEvaluation(unittest.TestCase):

    def test_retrieval_runner(self):

        rows = [
            row(A, 15),
            row(B, 16),
        ]

        case = RetrievalCase(
            "funds",
            "funds",
            PAYMENT,
            "INSUFFICIENT_FUNDS",
        )

        result = evaluate_retrieval(
            FakeClient(
                {
                    "response": "ignored",
                    "results": rows,
                    "result_count": 2,
                }
            ),
            case,
        )

        self.assertTrue(result["passed"])

    def test_negative_retrieval_fails_on_leak(self):

        case = RetrievalCase(
            "empty",
            "funds",
            frozenset(),
            tenant_id="BANK999",
        )

        result = evaluate_retrieval(
            FakeClient(
                {
                    "results": [row(A, 15)],
                    "result_count": 1,
                }
            ),
            case,
        )

        self.assertFalse(result["passed"])

    def test_chat_runner(self):

        case = CHAT_CASES[0]

        rows = [
            row(A, 15),
            row(B, 16),
        ]

        sources = [source(r) for r in rows]

        chat = {
            "conversation_id": "demo",
            "answer_mode": case.mode,
            "transaction_id": case.transaction_id,
            "llm_used": False,
            "message": "\n".join(
                case.required_text
                + tuple(f'[{r["chunk_id"]}] {r["content"]}' for r in rows)
            ),
            "sources": sources,
            "retry_decision": {
                "allowed": False,
                "reason_code": case.retry_code,
            },
        }

        retrieval = {
            "results": rows,
            "result_count": len(rows),
        }

        good = evaluate_chat(
            FakeClient(
                chat,
                retrieval,
            ),
            case,
        )

        self.assertTrue(good["passed"])

        chat["retry_decision"]["allowed"] = True

        bad = evaluate_chat(
            FakeClient(
                chat,
                retrieval,
            ),
            case,
        )

        self.assertFalse(bad["passed"])

    def test_error_fails_case(self):

        case = RetrievalCase(
            "funds",
            "funds",
            PAYMENT,
        )

        result = safe_evaluate(
            evaluate_retrieval,
            FakeClient({}),
            case,
            "retrieval",
        )

        self.assertFalse(result["passed"])

        self.assertIn(
            "error",
            result,
        )

    def test_summary(self):

        result = summarize(
            [
                {
                    "suite": "chat",
                    "passed": False,
                    "metrics": {},
                }
            ]
        )

        self.assertEqual(
            result["failed"],
            1,
        )

        self.assertEqual(
            result["retry_policy_pass_rate"],
            0.0,
        )

        self.assertIsNone(result["mrr"])


if __name__ == "__main__":

    unittest.main()
