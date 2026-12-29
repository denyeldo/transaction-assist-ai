import argparse
import json
import math

from pathlib import Path
from statistics import mean

from app.rag.cross_encoder_reranker import MODEL_ID

from evaluation.client import EvaluationClient
from evaluation.datasets import RETRIEVAL_CASES
from evaluation.metrics import chunk_key, retrieval_metrics


MODES = (
    ("vector", "vector", False, "heuristic"),
    ("keyword", "keyword", False, "heuristic"),
    ("hybrid", "hybrid", False, "heuristic"),
    ("hybrid_reranked", "hybrid", True, "heuristic"),
)

CROSS_MODE = (
    "hybrid_cross_encoder",
    "hybrid",
    True,
    "cross_encoder",
)


def ndcg_at_k(retrieved, relevant, k):

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant:
        return None

    seen = set()
    dcg = 0.0

    for rank, key in enumerate(retrieved[:k], 1):

        if key in relevant and key not in seen:

            dcg += 1 / math.log2(rank + 1)

        seen.add(key)

    ideal = sum(
        1 / math.log2(rank + 1)
        for rank in range(
            1,
            min(k, len(relevant)) + 1,
        )
    )

    return dcg / ideal


def check_results(
    data,
    case,
    mode,
    rerank,
    k,
    reranker="heuristic",
    candidate_k=20,
):

    rows = data["results"]

    checks = [
        data["tenant_id"] == case.tenant_id,
        data["search_mode"] == mode,
        data["reranked"] == rerank,

        data["reranker"] == (
            reranker if rerank else None
        ),

        data["result_count"] == len(rows) <= k,

        len({
            row["chunk_id"] for row in rows
        }) == len(rows),

        len({
            chunk_key(row) for row in rows
        }) == len(rows),

        bool(case.gold) or not rows,
    ]

    if rerank and reranker == "cross_encoder":

        count = data["rerank_candidate_count"]

        checks.extend([
            data["reranker_model"] == MODEL_ID,
            isinstance(count, int),
            len(rows) <= count <= 2 * candidate_k,
            len(rows) == min(k, count),
        ])

    scores = []

    for row in rows:

        metadata = row["chunk_metadata"]

        checks.extend([
            metadata.get("tenant_id") == case.tenant_id,

            metadata.get("metadata_revision") == 1,

            metadata.get("identity_validated") is True,

            metadata.get("document_id") == row["document_id"],

            metadata.get("version") == row["version"],

            metadata.get("chunk_index") == row["chunk_index"],

            row["similarity"] >= 0.3 - 1e-9,

            case.document_id is None
            or row["document_id"] == case.document_id,

            case.version is None
            or row["version"] == case.version,

            case.error_code is None
            or metadata.get("error_code") == case.error_code,
        ])

        score = row[
            "rerank_score" if rerank else "ranking_score"
        ]

        checks.append(
            isinstance(score, (int, float))
            and math.isfinite(score)
        )

        scores.append(score)

    if all(checks):

        return all(
            a >= b
            for a, b in zip(scores, scores[1:])
        )

    return False


def evaluate_case(
    client,
    case,
    label,
    mode,
    rerank,
    k,
    candidate_k,
    reranker="heuristic",
):

    body = {
        "tenant_id": case.tenant_id,
        "query": case.query,
        "top_k": k,
        "candidate_k": candidate_k,
        "min_similarity": 0.3,
        "search_mode": mode,
        "rerank": rerank,
        "reranker": reranker,
    }

    for field in (
        "document_id",
        "version",
        "error_code",
    ):

        value = getattr(case, field)

        if value is not None:
            body[field] = value

    result = {
        "mode": label,
        "case": case.name,
    }

    try:

        data, latency = client.post(
            "/api/v1/knowledge/search",
            body,
        )

        keys = [
            chunk_key(row)
            for row in data["results"]
        ]

        metrics = retrieval_metrics(
            keys,
            case.gold,
            k,
        )

        metrics["ndcg_at_k"] = ndcg_at_k(
            keys,
            case.gold,
            k,
        )

        result.update(
            checks_passed=check_results(
                data,
                case,
                mode,
                rerank,
                k,
                reranker,
                candidate_k,
            ),
            latency_ms=round(latency, 2),
            retrieved=keys,
            metrics=metrics,
        )

    except Exception as exc:

        result.update(
            checks_passed=False,
            error=str(exc),
        )

    return result


def summarize(results):

    summary = {
        "cases": len(results),
        "failed_checks": sum(
            not row["checks_passed"]
            for row in results
        ),
    }

    for field in (
        "precision_at_k",
        "returned_precision",
        "recall_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
    ):

        values = [
            row["metrics"][field]
            for row in results
            if row["checks_passed"]
            and row.get("metrics", {}).get(field) is not None
        ]

        summary[field] = (
            round(mean(values), 4)
            if values else None
        )

    latencies = [
        row["latency_ms"]
        for row in results
        if row["checks_passed"]
    ]

    summary["mean_latency_ms"] = (
        round(mean(latencies), 2)
        if latencies else None
    )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--include-cross-encoder",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default="evaluation_reports/hybrid_comparison.json",
    )

    args = parser.parse_args()

    if (
        not 1 <= args.top_k <= 20
        or not args.top_k <= args.candidate_k <= 100
    ):

        parser.error(
            "Require 1 <= top-k <= 20 "
            "and top-k <= candidate-k <= 100"
        )

    if args.timeout <= 0:

        parser.error("timeout must be positive")

    client = EvaluationClient(
        args.base_url,
        args.timeout,
    )

    results = []
    summary = {}

    modes = (
        MODES + (CROSS_MODE,)
        if args.include_cross_encoder
        else MODES
    )

    for label, mode, rerank, reranker in modes:

        warmup = evaluate_case(
            client,
            RETRIEVAL_CASES[0],
            label,
            mode,
            rerank,
            args.top_k,
            args.candidate_k,
            reranker,
        )

        if not warmup["checks_passed"]:

            print(
                f"[WARMUP FAIL] {label}: "
                f"{warmup.get('error', 'invalid response')}"
            )

        mode_results = []

        for case in RETRIEVAL_CASES:

            result = evaluate_case(
                client,
                case,
                label,
                mode,
                rerank,
                args.top_k,
                args.candidate_k,
                reranker,
            )

            mode_results.append(result)

            status = (
                "PASS"
                if result["checks_passed"]
                else "FAIL"
            )

            print(
                f"[{status}] {label}: {case.name}"
            )

            if "error" in result:

                print(result["error"])

        results.extend(mode_results)

        summary[label] = summarize(mode_results)

    report = {
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "summary": summary,
        "results": results,
    }

    path = Path(args.output)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    print(f"Report saved: {path}")

    return int(
        any(
            not result["checks_passed"]
            for result in results
        )
    )


if __name__ == "__main__":

    raise SystemExit(main())