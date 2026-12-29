from evaluation.datasets import ChunkKey


def chunk_key(item: dict) -> ChunkKey:

    return (
        item["document_id"],
        item["version"],
        item["chunk_index"],
    )


def retrieval_metrics(
    retrieved: list[ChunkKey],
    relevant: frozenset[ChunkKey],
    k: int,
) -> dict:

    if k <= 0:

        raise ValueError("k must be greater than zero")

    top = retrieved[:k]

    if not relevant:

        return {
            "precision_at_k": None,
            "returned_precision": None,
            "recall_at_k": None,
            "reciprocal_rank": None,
        }

    hits = len(set(top) & relevant)

    first = next(
        (rank for rank, key in enumerate(top, 1) if key in relevant),
        None,
    )

    return {
        "precision_at_k": hits / k,
        "returned_precision": (hits / len(top) if top else 0.0),
        "recall_at_k": (hits / len(relevant)),
        "reciprocal_rank": (1 / first if first else 0.0),
    }


def citation_metrics(
    sources: list[dict],
    retrieved: list[dict],
    relevant: frozenset[ChunkKey],
    message: str,
) -> dict:

    candidates = {chunk_key(row): row for row in retrieved}

    valid_keys = set()

    seen = set()

    for source in sources:

        key = chunk_key(source)

        if key in seen:
            continue

        seen.add(key)

        candidate = candidates.get(key)

        if candidate is None:
            continue

        metadata = candidate["chunk_metadata"]

        valid = (
            source["chunk_id"] == candidate["chunk_id"]
            and source["source"] == candidate["source"]
            and source.get("error_code") == metadata.get("error_code")
            and source.get("page") == metadata.get("page")
            and source["excerpt"] == candidate["content"]
            and f'[{source["chunk_id"]}] {source["excerpt"]}' in message
        )

        if valid:

            valid_keys.add(key)

    relevant_hits = len(valid_keys & relevant)

    return {
        "citation_provenance": (len(valid_keys) / len(sources) if sources else None),
        "citation_relevance": (relevant_hits / len(sources) if sources else None),
        "citation_coverage": (relevant_hits / len(relevant) if relevant else None),
    }
