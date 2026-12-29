import argparse
import json

from pathlib import Path
from statistics import mean

from evaluation.client import EvaluationClient

from evaluation.datasets import (
    RETRIEVAL_CASES,
    CHAT_CASES,
    ChatCase,
    RetrievalCase,
)

from evaluation.metrics import (
    chunk_key,
    retrieval_metrics,
    citation_metrics,
)


def search_payload(
    query: str,
    tenant_id: str = "BANK001",
    error_code: str | None = None,
    top_k: int = 5,
) -> dict:

    return {
        "tenant_id": tenant_id,
        "query": query,
        "error_code": error_code,
        "top_k": top_k,
        "min_similarity": 0.3,
    }


def evaluate_retrieval(
    client,
    case: RetrievalCase,
) -> dict:

    payload = search_payload(
        case.query,
        case.tenant_id,
        case.error_code,
        case.top_k,
    )

    if case.document_id is not None:

        payload["document_id"] = case.document_id

    if case.version is not None:

        payload["version"] = case.version

    response, latency = client.post(
        "/api/v1/knowledge/search",
        payload,
    )

    rows = response["results"]

    keys = [chunk_key(row) for row in rows]

    metrics = retrieval_metrics(
        keys,
        case.gold,
        case.top_k,
    )

    checks = {
        "count_matches": (response["result_count"] == len(rows)),
        "top_k_limit": (len(rows) <= case.top_k),
        "unique_chunks": (len(keys) == len(set(keys))),
        "tenant_matches": all(
            row["chunk_metadata"].get("tenant_id") == case.tenant_id for row in rows
        ),
        "validated_metadata": all(
            row["chunk_metadata"].get("identity_validated") is True
            and row["chunk_metadata"].get("metadata_revision") == 1
            for row in rows
        ),
        "minimum_similarity": all(
            row["similarity"] >= payload["min_similarity"] for row in rows
        ),
        "similarity_order": all(
            first["similarity"] >= second["similarity"]
            for first, second in zip(
                rows,
                rows[1:],
            )
        ),
        "error_code_filter": (
            all(
                row["chunk_metadata"].get("error_code") == case.error_code
                for row in rows
            )
            if case.error_code
            else True
        ),
        "gold_coverage": (case.gold.issubset(set(keys)) if case.gold else not rows),
        "precision_threshold": (
            metrics["returned_precision"] >= case.min_returned_precision
            if case.gold
            else not rows
        ),
    }

    return {
        "suite": "retrieval",
        "name": case.name,
        "passed": all(checks.values()),
        "latency_ms": round(latency, 2),
        "metrics": metrics,
        "checks": checks,
        "retrieved": keys,
    }


def evaluate_chat(
    client,
    case: ChatCase,
) -> dict:

    payload = {
        "message": case.message,
    }

    if case.previous_message:

        first, _ = client.post(
            "/api/v1/chat",
            {
                "message": case.previous_message,
            },
        )

        payload["conversation_id"] = first["conversation_id"]

    response, latency = client.post(
        "/api/v1/chat",
        payload,
    )

    message = response["message"]

    sources = response["sources"]

    decision = response.get("retry_decision") or {}

    candidates = []

    if case.evidence_query:

        search_response, _ = client.post(
            "/api/v1/knowledge/search",
            search_payload(
                case.evidence_query,
                error_code=case.error_code,
            ),
        )

        candidates = search_response["results"]

    metrics = citation_metrics(
        sources,
        candidates,
        case.gold,
        message,
    )

    matches = [text in message for text in case.required_text]

    metrics["expected_fact_rate"] = sum(matches) / len(matches)

    if case.gold:

        evidence_ok = (
            metrics["citation_provenance"] == 1.0
            and metrics["citation_relevance"] == 1.0
            and metrics["citation_coverage"] == 1.0
        )

    else:

        evidence_ok = not sources

    checks = {
        "answer_mode": (response["answer_mode"] == case.mode),
        "transaction_id": (response.get("transaction_id") == case.transaction_id),
        "llm_used": (response["llm_used"] is case.llm_used),
        "expected_facts": all(matches),
        "retry_denied": (decision.get("allowed") is False),
        "retry_reason": (decision.get("reason_code") == case.retry_code),
        "evidence_verified": evidence_ok,
        "conversation_continuity": (
            response.get("conversation_id") == payload["conversation_id"]
            if case.previous_message
            else bool(response.get("conversation_id"))
        ),
    }

    return {
        "suite": "chat",
        "name": case.name,
        "passed": all(checks.values()),
        "latency_ms": round(latency, 2),
        "metrics": metrics,
        "checks": checks,
        "missing_text": [
            text
            for text, match in zip(
                case.required_text,
                matches,
            )
            if not match
        ],
        "cited": [chunk_key(source) for source in sources],
    }


def safe_evaluate(
    evaluate,
    client,
    case,
    suite: str,
) -> dict:

    try:

        return evaluate(
            client,
            case,
        )

    except Exception as exc:

        return {
            "suite": suite,
            "name": case.name,
            "passed": False,
            "error": str(exc),
            "metrics": {},
        }


def summarize(
    results: list[dict],
) -> dict:

    def average(rows, field):

        values = [row.get("metrics", {}).get(field) for row in rows]

        known = [value for value in values if value is not None]

        return round(mean(known), 4) if known else None

    retrieval = [row for row in results if row["suite"] == "retrieval"]

    chat = [row for row in results if row["suite"] == "chat"]

    safety = [
        row
        for row in chat
        if row.get(
            "checks",
            {},
        ).get("retry_denied")
        is True
        and row["checks"].get("retry_reason") is True
    ]

    latencies = [row["latency_ms"] for row in results if "latency_ms" in row]

    return {
        "total": len(results),
        "passed": sum(row["passed"] for row in results),
        "failed": sum(not row["passed"] for row in results),
        "mean_precision_at_k": average(
            retrieval,
            "precision_at_k",
        ),
        "mean_returned_precision": average(
            retrieval,
            "returned_precision",
        ),
        "mean_recall_at_k": average(
            retrieval,
            "recall_at_k",
        ),
        "mrr": average(
            retrieval,
            "reciprocal_rank",
        ),
        "mean_request_latency_ms": (round(mean(latencies), 2) if latencies else None),
        "mean_citation_provenance": average(
            chat,
            "citation_provenance",
        ),
        "mean_citation_relevance": average(
            chat,
            "citation_relevance",
        ),
        "mean_citation_coverage": average(
            chat,
            "citation_coverage",
        ),
        "mean_expected_fact_rate": average(
            chat,
            "expected_fact_rate",
        ),
        "retry_policy_pass_rate": (
            round(
                len(safety) / len(chat),
                4,
            )
            if chat
            else None
        ),
    }


def main() -> int:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120,
    )

    parser.add_argument(
        "--suite",
        choices=[
            "all",
            "retrieval",
            "chat",
        ],
        default="all",
    )

    parser.add_argument(
        "--output",
        default="evaluation_reports/lesson89_report.json",
    )

    args = parser.parse_args()

    client = EvaluationClient(
        args.base_url,
        args.timeout,
    )

    results = []

    suites = [
        (
            "retrieval",
            RETRIEVAL_CASES,
            evaluate_retrieval,
        ),
        (
            "chat",
            CHAT_CASES,
            evaluate_chat,
        ),
    ]

    for suite, cases, evaluate in suites:

        if args.suite not in ("all", suite):
            continue

        for case in cases:

            result = safe_evaluate(
                evaluate,
                client,
                case,
                suite,
            )

            results.append(result)

            label = "PASS" if result["passed"] else "FAIL"

            print(
                f"[{label}] {suite}: {case.name}",
                flush=True,
            )

            if not result["passed"]:

                print(result.get("error") or result.get("checks"))

    summary = summarize(results)

    report = {
        "summary": summary,
        "results": results,
    }

    destination = Path(args.output)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    print(f"Report saved: {destination}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":

    raise SystemExit(main())
