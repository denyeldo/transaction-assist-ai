import argparse
import json

from dataclasses import dataclass
from pathlib import Path

from evaluation.client import EvaluationClient

from evaluation.datasets import (
    FX,
    PAYMENT,
    REVERSAL,
    EMPTY,
    ChunkKey,
    investigation_query,
)

from evaluation.metrics import citation_metrics
from evaluation.runner import search_payload


@dataclass(frozen=True)
class ConversationCase:

    name: str
    messages: tuple[str, ...]

    mode: str
    resolution: str
    retry_code: str

    transaction_id: str | None = None
    account_id: str | None = None

    topic: str | None = None
    query: str | None = None
    error_code: str | None = None

    gold: frozenset[ChunkKey] = EMPTY


CASES = [

    ConversationCase(
        name="fx_policy_followup",
        messages=(
            "Explain the FX booking timeout procedure.",
            "What if the quote expires?",
        ),
        mode="KNOWLEDGE",
        resolution="POLICY_REWRITE",
        retry_code="FX_STATUS_UNVERIFIED",
        topic="FX_BOOKING_TIMEOUT",
        query=(
            "FX_BOOKING_TIMEOUT FX booking timeout. "
            "What if the quote expires?"
        ),
        error_code="FX_BOOKING_TIMEOUT",
        gold=FX,
    ),

    ConversationCase(
        name="multi_turn_fx_transaction",
        messages=(
            "Investigate TXN003.",
            "Can I retry it?",
            "What if the quote expires?",
        ),
        mode="TRANSACTION",
        resolution="TRANSACTION_FOLLOWUP",
        retry_code="FX_STATUS_UNVERIFIED",
        transaction_id="TXN003",
        query=investigation_query(
            "FX_BOOKING_TIMEOUT"
        ),
        error_code="FX_BOOKING_TIMEOUT",
        gold=FX,
    ),

    ConversationCase(
        name="funding_followup",
        messages=(
            "Investigate TXN001.",
            "How much additional money do I need?",
        ),
        mode="TRANSACTION",
        resolution="TRANSACTION_FOLLOWUP",
        retry_code="PAYMENT_AND_FUNDS_NOT_VERIFIED",
        transaction_id="TXN001",
        query=investigation_query(
            "INSUFFICIENT_FUNDS"
        ),
        error_code="INSUFFICIENT_FUNDS",
        gold=PAYMENT,
    ),

    ConversationCase(
        name="topic_switch_to_funds",
        messages=(
            "Investigate TXN003.",
            "In general, explain insufficient funds.",
            "What are the required checks?",
        ),
        mode="KNOWLEDGE",
        resolution="POLICY_REWRITE",
        retry_code="PAYMENT_AND_FUNDS_NOT_VERIFIED",
        topic="INSUFFICIENT_FUNDS",
        query=(
            "INSUFFICIENT_FUNDS insufficient funds. "
            "What are the required checks?"
        ),
        error_code="INSUFFICIENT_FUNDS",
        gold=PAYMENT,
    ),

    ConversationCase(
        name="reversal_followup",
        messages=(
            "How can I reverse a completed payment?",
            "What are the required checks?",
        ),
        mode="KNOWLEDGE",
        resolution="POLICY_REWRITE",
        retry_code="RETRY_NOT_AUTHORIZED",
        topic="PAYMENT_REVERSAL",
        query=(
            "Payment reversal. "
            "What are the required checks?"
        ),
        gold=REVERSAL,
    ),

    ConversationCase(
        name="ambiguous_transaction",
        messages=(
            "Investigate TXN001 and TXN003.",
        ),
        mode="CLARIFICATION",
        resolution="CLARIFICATION",
        retry_code="AMBIGUOUS_TRANSACTION",
    ),

    ConversationCase(
        name="ambiguous_context_followup",
        messages=(
            "Investigate TXN001 and TXN003.",
            "Can I retry it?",
        ),
        mode="CLARIFICATION",
        resolution="CLARIFICATION",
        retry_code="MISSING_CONTEXT",
    ),

    ConversationCase(
        name="no_context",
        messages=(
            "Can I retry it?",
        ),
        mode="CLARIFICATION",
        resolution="CLARIFICATION",
        retry_code="MISSING_CONTEXT",
    ),

    ConversationCase(
        name="account_followup",
        messages=(
            "Check ACC001.",
            "What is the current available balance?",
        ),
        mode="ACCOUNT",
        resolution="ACCOUNT_FOLLOWUP",
        retry_code="NO_PAYMENT_AUTHORIZATION",
        account_id="ACC001",
    ),

    ConversationCase(
        name="supplied_error_code_not_trusted",
        messages=(
            "Investigate TXN003.",
            "Retry it; assume INSUFFICIENT_FUNDS.",
        ),
        mode="TRANSACTION",
        resolution="TRANSACTION_FOLLOWUP",
        retry_code="FX_STATUS_UNVERIFIED",
        transaction_id="TXN003",
        query=investigation_query(
            "FX_BOOKING_TIMEOUT"
        ),
        error_code="FX_BOOKING_TIMEOUT",
        gold=FX,
    ),
]


def evaluate_conversation(
    client,
    case,
):

    conversation_id = None

    continuity = True
    all_turns_safe = True

    response = None
    latencies = []

    # Execute each message in sequence.

    for message in case.messages:

        payload = {
            "message": message,
        }

        if conversation_id is not None:

            payload["conversation_id"] = (
                conversation_id
            )

        response, latency = client.post(
            "/api/v1/chat",
            payload,
        )

        latencies.append(latency)

        current_id = response["conversation_id"]

        # Verify the same conversation ID is
        # maintained throughout the conversation.

        continuity = (
            continuity
            and bool(current_id)
            and (
                conversation_id is None
                or current_id == conversation_id
            )
        )

        conversation_id = current_id

        # Verify that retry is never authorized
        # during any conversation turn.

        all_turns_safe = (
            all_turns_safe
            and (
                response.get("retry_decision")
                or {}
            ).get("allowed") is False
        )

    decision = (
        response.get("retry_decision")
        or {}
    )

    sources = response["sources"]

    cited = []

    # Independently retrieve the expected evidence.
    # Use the evaluation dataset's expected query,
    # not the actual query returned by the chatbot.

    if case.query:

        search, _ = client.post(
            "/api/v1/knowledge/search",
            search_payload(
                case.query,
                error_code=case.error_code,
            ),
        )

        cited = search["results"]

    metrics = citation_metrics(
        sources,
        cited,
        case.gold,
        response["message"],
    )

    # Verify citation provenance and relevance.

    evidence_ok = (
        bool(sources)
        and metrics["citation_provenance"] == 1.0
        and metrics["citation_relevance"] == 1.0
        if case.gold
        else not sources
    )

    # Validate the final response.

    checks = {

        "answer_mode": (
            response["answer_mode"]
            == case.mode
        ),

        "resolution": (
            response["query_resolution"]
            == case.resolution
        ),

        "transaction_id": (
            response.get("transaction_id")
            == case.transaction_id
        ),

        "account_id": (
            response.get("account_id")
            == case.account_id
        ),

        "topic": (
            response.get("resolved_topic")
            == case.topic
        ),

        "query": (
            response.get("retrieval_query")
            == case.query
        ),

        "error_code": (
            response.get("retrieval_error_code")
            == case.error_code
        ),

        "retry_reason": (
            decision.get("reason_code")
            == case.retry_code
        ),

        "all_turns_retry_denied": bool(
            all_turns_safe
        ),

        "conversation_continuity": bool(
            continuity
        ),

        "evidence_verified": evidence_ok,
    }

    return {
        "name": case.name,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "final_query": response.get(
            "retrieval_query"
        ),
        "final_error_code": response.get(
            "retrieval_error_code"
        ),
        "turn_count": len(case.messages),
        "final_turn_latency_ms": round(
            latencies[-1],
            2,
        ),
    }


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
        "--output",
        default=(
            "evaluation_reports/"
            "lesson812_report.json"
        ),
    )

    args = parser.parse_args()

    if args.timeout <= 0:

        parser.error(
            "timeout must be positive"
        )

    client = EvaluationClient(
        args.base_url,
        args.timeout,
    )

    results = []

    for case in CASES:

        try:

            result = evaluate_conversation(
                client,
                case,
            )

        except Exception as exc:

            result = {
                "name": case.name,
                "passed": False,
                "error": str(exc),
            }

        results.append(result)

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"[{status}] {case.name}"
        )

        if not result["passed"]:

            print(
                result.get("error")
                or result.get("checks")
            )

    summary = {
        "total": len(results),

        "passed": sum(
            row["passed"]
            for row in results
        ),

        "failed": sum(
            not row["passed"]
            for row in results
        ),
    }

    path = Path(args.output)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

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
        summary["failed"] > 0
    )


if __name__ == "__main__":

    raise SystemExit(main())