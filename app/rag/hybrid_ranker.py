import re
from dataclasses import dataclass, replace


STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on",
    "for", "is", "are", "was", "were", "be", "been", "how",
    "can", "could", "i", "my", "me", "what", "with", "by",
    "it", "that", "this", "do", "does", "please",
})


@dataclass(frozen=True)
class RankedCandidate:
    chunk_id: int
    ranking_score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None


def terms(text: str) -> list[str]:
    return list(dict.fromkeys(
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP_WORDS
    ))


def keyword_query(query: str) -> str | None:
    words = terms(query)[:16]

    return " OR ".join(words) if words else None


def fuse_rankings(
    vector_ids: list[int],
    keyword_ids: list[int],
    constant: int = 60,
) -> list[RankedCandidate]:

    if constant <= 0:
        raise ValueError("RRF constant must be positive")

    vector_ranks = {
        chunk_id: rank
        for rank, chunk_id in enumerate(dict.fromkeys(vector_ids), 1)
    }

    keyword_ranks = {
        chunk_id: rank
        for rank, chunk_id in enumerate(dict.fromkeys(keyword_ids), 1)
    }

    candidates = []

    for chunk_id in vector_ranks.keys() | keyword_ranks.keys():

        vr = vector_ranks.get(chunk_id)
        kr = keyword_ranks.get(chunk_id)

        score = (
            (1 / (constant + vr) if vr is not None else 0.0)
            + (1 / (constant + kr) if kr is not None else 0.0)
        )

        candidates.append(
            RankedCandidate(chunk_id, score, vr, kr)
        )

    return sorted(
        candidates,
        key=lambda c: (-c.ranking_score, c.chunk_id),
    )


def rerank_candidates(
    candidates: list[RankedCandidate],
    query: str,
    contents: dict[int, str],
) -> list[RankedCandidate]:

    if not candidates:
        return []

    query_terms = set(terms(query)[:16])
    max_score = max(c.ranking_score for c in candidates)

    ranked = []

    for candidate in candidates:

        document_terms = set(
            terms(contents[candidate.chunk_id])
        )

        coverage = (
            len(query_terms & document_terms) / len(query_terms)
            if query_terms else 0.0
        )

        normalized = (
            candidate.ranking_score / max_score
            if max_score > 0 else 0.0
        )

        score = 0.7 * coverage + 0.3 * normalized

        ranked.append(
            replace(candidate, rerank_score=score)
        )

    return sorted(
        ranked,
        key=lambda c: (
            -c.rerank_score,
            -c.ranking_score,
            c.chunk_id,
        ),
    )