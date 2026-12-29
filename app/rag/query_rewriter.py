import re
from dataclasses import dataclass


TXN_ID = re.compile(
    r"(?<![A-Z0-9_])TXN[0-9]+(?![A-Z0-9_])",
    re.I,
)

ACC_ID = re.compile(
    r"(?<![A-Z0-9_])ACC[0-9]+(?![A-Z0-9_])",
    re.I,
)

RESET = re.compile(
    r"\b(?:in general|generally|new topic|different topic|separate question|"
    r"unrelated|forget (?:the|that|this|previous) topic|"
    r"what (?:is|are) (?:an?|the definition of))\b",
    re.I,
)

REFERENCE = re.compile(
    r"\b(?:it|its|this transaction|that transaction|same transaction|"
    r"this payment|that payment|this account|that account)\b",
    re.I,
)

BALANCE = re.compile(
    r"\b(?:(?:current|available|ledger|earmarked|account|my|its|the) balance(?!\s+sheet)|"
    r"earmarked amount|available funds|"
    r"how much (?:money )?(?:is available|do i have))\b"
    r"|^\s*balance[?!.]*$",
    re.I,
)

FOLLOWUP = re.compile(
    r"\b(?:how much (?:additional|more)|shortfall|current balance|"
    r"available balance|ledger balance|earmarked balance|"
    r"(?:can|could|should|may) i (?:safely )?(?:re[- ]?try|try again|proceed)|"
    r"try again|"
    r"quote (?:validity|expires?|expired|expiry|expiration)|"
    r"booking status|what (?:are|were) (?:the )?(?:required )?(?:checks|steps)|"
    r"what checks (?:are|should|do)|when should i escalate|"
    r"what should i do next|what (?:does|did) it mean|"
    r"what about it|tell me more about it|what is (?:its|the) status|"
    r"why did it fail|what happened to it)\b"
    r"|^\s*(?:please )?re[- ]?try\b",
    re.I,
)

ACTION = re.compile(
    r"\b(?:retry|re[- ]?try|reverse|reversal|verify|check|"
    r"approve|proceed|pay|transfer|send|execute|resubmit|cancel|fail|failed|"
    r"expires?|expired|escalate)\b",
    re.I,
)

PAYMENT_ACTION = re.compile(
    r"\b(?:retry|re[- ]?try|try again|reverse|reversal|pay|transfer|send|"
    r"execute|resubmit|cancel|proceed)\b",
    re.I,
)


TOPICS = {
    "FX_BOOKING_TIMEOUT": (
        "FX_BOOKING_TIMEOUT FX booking timeout",
        "FX_BOOKING_TIMEOUT",
    ),
    "INSUFFICIENT_FUNDS": (
        "INSUFFICIENT_FUNDS insufficient funds",
        "INSUFFICIENT_FUNDS",
    ),
    "BENEFICIARY_ACCOUNT_INVALID": (
        "BENEFICIARY_ACCOUNT_INVALID invalid beneficiary account",
        "BENEFICIARY_ACCOUNT_INVALID",
    ),
    "PAYMENT_REVERSAL": (
        "Payment reversal",
        None,
    ),
}


def ids_in(pattern, text):

    return list(
        dict.fromkeys(
            match.upper()
            for match in pattern.findall(text)
        )
    )


def policy_topics(message: str) -> list[str]:

    topics = []

    if re.search(
        r"\bFX_BOOKING_TIMEOUT\b",
        message,
        re.I,
    ) or (
        re.search(
            r"\b(?:fx|foreign exchange)\b",
            message,
            re.I,
        )
        and re.search(
            r"\b(?:booking|timeout|timed out)\b",
            message,
            re.I,
        )
    ):
        topics.append("FX_BOOKING_TIMEOUT")

    if re.search(
        r"\b(?:INSUFFICIENT_FUNDS|insufficient funds|not enough money)\b",
        message,
        re.I,
    ):
        topics.append("INSUFFICIENT_FUNDS")

    if re.search(
        r"\b(?:BENEFICIARY_ACCOUNT_INVALID|invalid beneficiary account|"
        r"beneficiary account (?:is )?invalid)\b",
        message,
        re.I,
    ):
        topics.append("BENEFICIARY_ACCOUNT_INVALID")

    if re.search(
        r"\b(?:reverse|reversed|reversing|reversals?)\b",
        message,
        re.I,
    ):
        topics.append("PAYMENT_REVERSAL")

    return topics


@dataclass(frozen=True)
class QueryResolution:

    answer_mode: str
    query_resolution: str = "DIRECT"

    transaction_id: str | None = None
    account_id: str | None = None

    topic: str | None = None
    retrieval_query: str | None = None
    error_code: str | None = None

    clarification: str | None = None
    reason_code: str | None = None


class QueryRewriter:

    MAX_HISTORY_MESSAGES = 20
    MAX_QUERY_LENGTH = 4000

    @staticmethod
    def clarify(
        message,
        reason_code="MISSING_CONTEXT",
    ):

        return QueryResolution(
            answer_mode="CLARIFICATION",
            query_resolution="CLARIFICATION",
            clarification=message,
            reason_code=reason_code,
        )

    def knowledge(
        self,
        message,
        topic=None,
        rewrite=False,
    ):

        anchor, code = (
            TOPICS[topic]
            if topic
            else (None, None)
        )

        query = (
            f"{anchor}. {message}"
            if rewrite
            else message
        )

        if len(query) > self.MAX_QUERY_LENGTH:

            return self.clarify(
                "Please shorten your question and specify the policy topic.",
                "QUERY_TOO_LONG",
            )

        return QueryResolution(
            answer_mode="KNOWLEDGE",
            query_resolution=(
                "POLICY_REWRITE"
                if rewrite
                else "DIRECT"
            ),
            topic=topic,
            retrieval_query=query,
            error_code=code,
        )

    def resolve_turn(
        self,
        message,
        previous=None,
    ):

        message = message.strip()

        if not message:

            return self.clarify(
                "Please enter a question."
            )

        transactions = ids_in(
            TXN_ID,
            message,
        )

        accounts = ids_in(
            ACC_ID,
            message,
        )

        if len(transactions) > 1:

            return self.clarify(
                "Please specify one transaction ID for this investigation.",
                "AMBIGUOUS_TRANSACTION",
            )

        if len(accounts) > 1:

            return self.clarify(
                "Please specify one account ID.",
                "AMBIGUOUS_ACCOUNT",
            )

        if transactions and accounts:

            return self.clarify(
                "Please specify whether to investigate a transaction or an account.",
                "AMBIGUOUS_REFERENCE",
            )

        if transactions:

            return QueryResolution(
                answer_mode="TRANSACTION",
                transaction_id=transactions[0],
            )

        if accounts:

            return QueryResolution(
                answer_mode="ACCOUNT",
                account_id=accounts[0],
            )

        reset = bool(
            RESET.search(message)
        )

        if reset:

            previous = None

        topics = policy_topics(message)

        reference = bool(
            REFERENCE.search(message)
        )

        followup = bool(
            FOLLOWUP.search(message)
            or BALANCE.search(message)
            or (
                reference
                and ACTION.search(message)
            )
        )

        # Transaction follow-up.
        # Transaction facts must come from the database,
        # not from an error code asserted by the user.

        if (
            previous
            and previous.answer_mode == "TRANSACTION"
            and followup
            and (reference or not topics)
        ):

            return QueryResolution(
                answer_mode="TRANSACTION",
                query_resolution="TRANSACTION_FOLLOWUP",
                transaction_id=previous.transaction_id,
            )

        if len(topics) > 1:

            return self.clarify(
                "Please ask about one policy topic at a time.",
                "AMBIGUOUS_POLICY_TOPIC",
            )

        # Explicit policy topic starts a new context.

        if topics:

            return self.knowledge(
                message,
                topics[0],
            )

        # General questions do not inherit old context.

        if not followup or (
            reset and not reference
        ):

            return self.knowledge(message)

        # Account follow-up.

        if (
            previous
            and previous.answer_mode == "ACCOUNT"
        ):

            if (
                BALANCE.search(message)
                and not PAYMENT_ACTION.search(message)
            ):

                return QueryResolution(
                    answer_mode="ACCOUNT",
                    query_resolution="ACCOUNT_FOLLOWUP",
                    account_id=previous.account_id,
                )

            return self.clarify(
                "Please specify a transaction ID or policy topic for this question.",
                "TRANSACTION_CONTEXT_REQUIRED",
            )

        # Policy follow-up.
        # Rewrite the question using the previous topic.

        if (
            previous
            and previous.answer_mode == "KNOWLEDGE"
            and previous.topic
        ):

            return self.knowledge(
                message,
                previous.topic,
                rewrite=True,
            )

        return self.clarify(
            "Please specify the transaction ID, account ID or banking policy topic."
        )

    def resolve(
        self,
        message,
        history,
    ):

        previous = None

        # Reconstruct conversation context using
        # recent user messages only.
        # Never trust assistant-generated identifiers.

        for item in history[
            -self.MAX_HISTORY_MESSAGES:
        ]:

            if item.role == "user":

                previous = self.resolve_turn(
                    item.content,
                    previous,
                )

        return self.resolve_turn(
            message,
            previous,
        )