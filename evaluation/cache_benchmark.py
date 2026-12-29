import argparse
import json
import math

from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from evaluation.client import EvaluationClient


SEARCH_PATH = "/api/v1/knowledge/search"

STATS_PATH = "/api/v1/knowledge/cache/stats"


MODES = {
    "vector": (
        "vector",
        False,
        "heuristic",
    ),

    "keyword": (
        "keyword",
        False,
        "heuristic",
    ),

    "hybrid": (
        "hybrid",
        False,
        "heuristic",
    ),

    "heuristic": (
        "hybrid",
        True,
        "heuristic",
    ),

    "cross_encoder": (
        "hybrid",
        True,
        "cross_encoder",
    ),
}


# -----------------------------------------------------
# Cache statistics
# -----------------------------------------------------

def get_cache_stats(client):

    url = (
        client.base_url
        + STATS_PATH
    )

    with urlopen(
        url,
        timeout=client.timeout,
    ) as response:

        return json.load(response)


# -----------------------------------------------------
# Latency calculations
# -----------------------------------------------------

def percentile(
    values,
    percentage,
):

    if not values:

        raise ValueError(
            "No latency measurements available"
        )

    if not 0 < percentage <= 100:

        raise ValueError(
            "Percentile must be between 0 and 100"
        )

    ordered = sorted(values)

    rank = math.ceil(
        percentage / 100 * len(ordered)
    )

    return ordered[rank - 1]


def latency_summary(values):

    return {
        "requests": len(values),

        "mean_ms": round(
            mean(values),
            3,
        ),

        "min_ms": round(
            min(values),
            3,
        ),

        "max_ms": round(
            max(values),
            3,
        ),

        "p50_ms": round(
            percentile(values, 50),
            3,
        ),

        "p95_ms": round(
            percentile(values, 95),
            3,
        ),

        "p99_ms": round(
            percentile(values, 99),
            3,
        ),
    }


# -----------------------------------------------------
# Cache counter comparison
# -----------------------------------------------------

def cache_delta(
    before,
    after,
):

    result = {}

    counters = [
        "hits",
        "misses",
        "evictions",
        "expirations",
    ]

    for cache_type in [
        "embedding",
        "retrieval",
    ]:

        data = {}

        for counter in counters:

            data[counter] = (
                after[cache_type][counter]
                - before[cache_type][counter]
            )

        total = (
            data["hits"]
            + data["misses"]
        )

        data["hit_rate"] = (

            round(
                data["hits"] / total,
                4,
            )

            if total > 0

            else 0.0
        )

        data["size"] = (
            after[cache_type]["size"]
        )

        result[cache_type] = data

    return result


# -----------------------------------------------------
# Compare retrieved evidence
# -----------------------------------------------------

def evidence_signature(response):

    return {
        "query": response["query"],
        "tenant_id": response["tenant_id"],
        "embedding_model": response["embedding_model"],
        "result_count": response["result_count"],
        "search_mode": response["search_mode"],
        "reranked": response["reranked"],
        "reranker": response.get("reranker"),
        "reranker_model": response.get("reranker_model"),

        "rerank_candidate_count": response.get(
            "rerank_candidate_count"
        ),

        "results": [

            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "version": row["version"],
                "source": row["source"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "chunk_metadata": row["chunk_metadata"],
            }

            for row in response["results"]
        ],
    }


# -----------------------------------------------------
# Verify response structure and metadata
# -----------------------------------------------------

def validate_response(
    response,
    payload,
    allow_empty=False,
):

    rows = response["results"]

    checks = [

        response["tenant_id"] == payload["tenant_id"],

        response["query"] == payload["query"],

        response["result_count"] == len(rows),

        len(rows) <= payload["top_k"],

        bool(rows) or allow_empty,

        response["search_mode"] == payload["search_mode"],

        response["reranked"] == payload["rerank"],

        response.get("reranker") == (
            payload["reranker"]
            if payload["rerank"]
            else None
        ),

        len({
            row["chunk_id"]
            for row in rows
        }) == len(rows),

        all(
            row["chunk_metadata"].get("tenant_id")
            == payload["tenant_id"]

            for row in rows
        ),
    ]

    if payload.get("error_code"):

        checks.append(
            all(
                row["chunk_metadata"].get(
                    "error_code"
                ) == payload["error_code"]

                for row in rows
            )
        )

    return all(checks)


# -----------------------------------------------------
# Knowledge search requests
# -----------------------------------------------------

def execute_search(
    client,
    payload,
    use_cache,
):

    cache_value = (
        "true"
        if use_cache
        else "false"
    )

    path = (
        f"{SEARCH_PATH}"
        f"?use_cache={cache_value}"
    )

    return client.post(
        path,
        payload,
    )


# -----------------------------------------------------
# Main benchmark
# -----------------------------------------------------

def run_benchmark(
    client,
    payload,
    iterations,
    warmups,
    allow_empty=False,
):

    initial_stats = get_cache_stats(
        client
    )

    if not initial_stats["enabled"]:

        raise RuntimeError(
            "Application cache is disabled"
        )

    # Warm up the database, embedding model,
    # optional reranker and retrieval cache.

    print("Warming up application...")

    for _ in range(warmups):

        execute_search(
            client,
            payload,
            use_cache=False,
        )

        execute_search(
            client,
            payload,
            use_cache=True,
        )

    # Exclude warmup calls from cache measurements.

    before = get_cache_stats(client)

    uncached_latencies = []
    cached_latencies = []

    reference = None

    evidence_consistent = True
    exact_response_consistent = True
    responses_valid = True

    result_count = 0

    print("Starting benchmark...")

    for iteration in range(iterations):

        # Alternate execution order to reduce
        # systematic ordering bias.

        if iteration % 2 == 0:

            uncached, uncached_ms = execute_search(
                client,
                payload,
                use_cache=False,
            )

            cached, cached_ms = execute_search(
                client,
                payload,
                use_cache=True,
            )

        else:

            cached, cached_ms = execute_search(
                client,
                payload,
                use_cache=True,
            )

            uncached, uncached_ms = execute_search(
                client,
                payload,
                use_cache=False,
            )

        uncached_latencies.append(
            uncached_ms
        )

        cached_latencies.append(
            cached_ms
        )

        current_signature = evidence_signature(
            uncached
        )

        if reference is None:

            reference = current_signature

        # Verify that the cached and uncached
        # paths return identical evidence and order.

        evidence_consistent = (
            evidence_consistent

            and current_signature == reference

            and evidence_signature(cached) == reference
        )

        # Additionally track exact JSON consistency,
        # including similarity and reranking scores.

        exact_response_consistent = (
            exact_response_consistent
            and cached == uncached
        )

        responses_valid = (
            responses_valid

            and validate_response(
                cached,
                payload,
                allow_empty,
            )

            and validate_response(
                uncached,
                payload,
                allow_empty,
            )
        )

        result_count = cached["result_count"]

        print(
            f"Iteration {iteration + 1:02d}: "
            f"uncached={uncached_ms:.2f} ms, "
            f"cached={cached_ms:.2f} ms"
        )

    after = get_cache_stats(client)

    delta = cache_delta(
        before,
        after,
    )

    uncached_summary = latency_summary(
        uncached_latencies
    )

    cached_summary = latency_summary(
        cached_latencies
    )

    uncached_mean = mean(
        uncached_latencies
    )

    cached_mean = mean(
        cached_latencies
    )

    speedup = (
        uncached_mean / cached_mean

        if cached_mean > 0

        else None
    )

    reduction = (
        (uncached_mean - cached_mean)
        / uncached_mean * 100

        if uncached_mean > 0

        else None
    )

    # The cached requests should all have been
    # served by the warmed retrieval cache.

    checks = {
        "responses_valid": responses_valid,

        "retrieved_evidence_consistent": (
            evidence_consistent
        ),

        "retrieval_cache_hits_verified": (
            delta["retrieval"]["hits"] == iterations
        ),

        "no_retrieval_cache_misses": (
            delta["retrieval"]["misses"] == 0
        ),

        "no_embedding_cache_access": (
            delta["embedding"]["hits"] == 0

            and delta["embedding"]["misses"] == 0
        ),
    }

    return {
        "passed": all(checks.values()),

        "request": payload,

        "iterations_per_mode": iterations,

        "warmup_iterations": warmups,

        "result_count": result_count,

        "uncached": uncached_summary,

        "cached": cached_summary,

        "speedup": (
            round(speedup, 2)

            if speedup is not None

            else None
        ),

        "latency_reduction_percent": (
            round(reduction, 2)

            if reduction is not None

            else None
        ),

        "exact_response_consistent": (
            exact_response_consistent
        ),

        "cache_delta": delta,

        "checks": checks,

        "samples_ms": {
            "uncached": [
                round(value, 3)
                for value in uncached_latencies
            ],

            "cached": [
                round(value, 3)
                for value in cached_latencies
            ],
        },
    }


# -----------------------------------------------------
# Command line execution
# -----------------------------------------------------

def main():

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
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--warmups",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--tenant-id",
        default="BANK001",
    )

    parser.add_argument(
        "--query",
        default="Payment failure resolution",
    )

    parser.add_argument(
        "--error-code",
        default="INSUFFICIENT_FUNDS",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--mode",
        choices=MODES.keys(),
        default="vector",
    )

    parser.add_argument(
        "--allow-empty",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default=(
            "evaluation_reports/"
            "lesson813_cache_report.json"
        ),
    )

    args = parser.parse_args()

    if args.iterations <= 0:

        parser.error(
            "iterations must be positive"
        )

    if args.warmups <= 0:

        parser.error(
            "warmups must be positive"
        )

    if not math.isfinite(args.timeout) or args.timeout <= 0:

        parser.error(
            "timeout must be finite and positive"
        )

    if not 1 <= args.top_k <= 20:

        parser.error(
            "top-k must be between 1 and 20"
        )

    query = args.query.strip()

    if not query:

        parser.error(
            "query must not be blank"
        )

    search_mode, rerank, reranker = MODES[
        args.mode
    ]

    payload = {
        "tenant_id": args.tenant_id,
        "query": query,
        "error_code": args.error_code or None,
        "top_k": args.top_k,
        "candidate_k": 20,
        "min_similarity": 0.3,
        "search_mode": search_mode,
        "rerank": rerank,
        "reranker": reranker,
    }

    client = EvaluationClient(
        args.base_url,
        args.timeout,
    )

    try:

        report = run_benchmark(
            client=client,
            payload=payload,
            iterations=args.iterations,
            warmups=args.warmups,
            allow_empty=args.allow_empty,
        )

    except Exception as exc:

        report = {
            "passed": False,
            "error": str(exc),
        }

    path = Path(
        args.output
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Keep the console output concise.
    # Individual latency samples remain in the report.

    summary = {
        key: value

        for key, value in report.items()

        if key != "samples_ms"
    }

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        f"Report saved: {path}"
    )

    return int(
        not report["passed"]
    )


if __name__ == "__main__":

    raise SystemExit(main())