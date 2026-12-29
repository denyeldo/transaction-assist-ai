import asyncio
import logging
import re

from decimal import Decimal
from uuid import uuid4

from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    RetryDecision,
)

from app.services.retry_policy import decide_retry
from app.rag.query_rewriter import QueryRewriter


logger = logging.getLogger(__name__)


SENSITIVE = re.compile(
    r"\b(?:retry|re[- ]?try|try again|proceed|execute|submit|send again|"
    r"resubmit|initiate|reverse|reversal|transfer again|book again)\b",
    re.I,
)


def enum_value(value):

    return getattr(value, "value", value)


def amount_text(value):

    return (
        format(Decimal(str(value)), ".4f")
        .rstrip("0")
        .rstrip(".")
    )


class ChatService:

    def __init__(
        self,
        llm_client,
        memory,
        rag_service,
        transaction_service=None,
        account_service=None,
    ):

        self.llm_client = llm_client
        self.memory = memory
        self.rag_service = rag_service

        self.query_rewriter = QueryRewriter()

        executor = getattr(
            llm_client,
            "tool_executor",
            None,
        )

        self.transaction_service = (
            transaction_service
            or getattr(
                executor,
                "transaction_service",
                None,
            )
        )

        self.account_service = (
            account_service
            or getattr(
                executor,
                "account_service",
                None,
            )
        )

        if self.transaction_service is None:

            from app.controllers.transaction_controller import (
                get_transaction_service,
            )

            self.transaction_service = (
                get_transaction_service()
            )

        if self.account_service is None:

            from app.controllers.account_controller import (
                get_account_service,
            )

            self.account_service = (
                get_account_service()
            )

    async def chat(
        self,
        request: ChatRequest,
    ) -> ChatResponse:

        conversation_id = (
            request.conversation_id
            or str(uuid4())
        )

        history = await asyncio.to_thread(
            self.memory.get_messages,
            conversation_id,
        )

        resolved = self.query_rewriter.resolve(
            request.message,
            history,
        )

        # Transaction investigation

        if resolved.answer_mode == "TRANSACTION":

            result = await self._investigate(
                resolved.transaction_id
            )

        # Account investigation

        elif resolved.answer_mode == "ACCOUNT":

            result = await self._account(
                resolved.account_id
            )

        # Knowledge retrieval

        elif resolved.answer_mode == "KNOWLEDGE":

            result = await self._knowledge(
                resolved.retrieval_query,
                resolved.error_code,
            )

        # Missing or ambiguous context

        else:

            result = {
                "message": resolved.clarification,
                "answer_mode": "CLARIFICATION",
                "retry_decision": RetryDecision(
                    reason_code=resolved.reason_code,
                    reason=(
                        "No unambiguous request "
                        "context was identified."
                    ),
                ),
            }

        settings = self.llm_client.settings

        response = ChatResponse(
            conversation_id=conversation_id,
            provider=settings.llm_provider,
            model=settings.llm_model,
            query_resolution=resolved.query_resolution,
            resolved_topic=resolved.topic,
            **result,
        )

        # Persist the original user message
        # and the assistant response.

        await asyncio.to_thread(
            self.memory.add_messages,
            conversation_id,
            [
                ChatMessage(
                    role="user",
                    content=request.message,
                ),
                ChatMessage(
                    role="assistant",
                    content=response.message,
                ),
            ],
        )

        return response

    async def _investigate(
        self,
        transaction_id,
    ):

        transaction = await asyncio.to_thread(
            self.transaction_service.get_transaction,
            transaction_id,
        )

        if transaction is None:

            return {
                "transaction_id": transaction_id,
                "answer_mode": "TRANSACTION",
                "message": (
                    f"Transaction {transaction_id} was not found. "
                    "Verify the ID. "
                    "No failure reason or account balance "
                    "can be verified."
                ),
                "retry_decision": RetryDecision(
                    reason_code="TRANSACTION_NOT_FOUND",
                    reason=(
                        "No matching transaction exists "
                        "in the accessible demo data."
                    ),
                ),
            }

        status = enum_value(
            transaction.status
        )

        code = enum_value(
            transaction.error_code
        )

        decision = decide_retry(
            status,
            code,
        )

        lines = [
            f"Verified transaction: {transaction_id}",
            f"Status: {status}",
            f"Recorded error code: {code or 'None'}",
            (
                f"Amount: {amount_text(transaction.amount)} "
                f"{transaction.currency}"
            ),
            f"Source account: {transaction.from_account}",
        ]

        # Handle insufficient funds.

        if (
            status == "FAILED"
            and code == "INSUFFICIENT_FUNDS"
        ):

            balance = await asyncio.to_thread(
                self.account_service.get_balance,
                transaction.from_account,
            )

            if (
                balance is not None
                and balance.currency == transaction.currency
            ):

                available = Decimal(
                    str(balance.available_balance)
                )

                amount = Decimal(
                    str(transaction.amount)
                )

                shortfall = max(
                    Decimal("0"),
                    amount - available,
                )

                lines.extend(
                    [
                        (
                            "Current ledger balance: "
                            f"{amount_text(balance.ledger_balance)} "
                            f"{balance.currency}"
                        ),
                        (
                            "Current earmarked balance: "
                            f"{amount_text(balance.earmarked_balance)} "
                            f"{balance.currency}"
                        ),
                        (
                            "Current available balance: "
                            f"{amount_text(available)} "
                            f"{balance.currency}"
                        ),
                        (
                            "Current funding shortfall "
                            "before additional fees: "
                            f"{amount_text(shortfall)} "
                            f"{balance.currency}"
                        ),
                        (
                            "Fees and account eligibility "
                            "have not been verified."
                        ),
                    ]
                )

            else:

                lines.append(
                    "Current funding shortfall cannot be verified: "
                    "balance unavailable or currency mismatch."
                )

        # Handle FX booking timeout.

        if (
            status == "FAILED"
            and code == "FX_BOOKING_TIMEOUT"
        ):

            lines.append(
                "Actual FX booking status: UNKNOWN "
                "(no FX status service is connected)."
            )

        # Add deterministic retry policy.

        lines += [
            "",
            decision.reason,
            "Required checks:",
        ] + [
            f"- {check}"
            for check in decision.required_checks
        ]

        sources = []

        retrieval_query = None
        retrieval_error_code = None

        # Retrieve SOP evidence using the actual
        # error code from the database.

        if (
            status == "FAILED"
            and isinstance(code, str)
        ):

            retrieval_query = (
                f"{code} resolution procedure "
                "verification safety escalation"
            )

            retrieval_error_code = code

            try:

                sources = await asyncio.to_thread(
                    self.rag_service.citations,
                    retrieval_query,
                    error_code=code,
                )

            except Exception:

                logger.exception(
                    "Knowledge retrieval unavailable"
                )

                lines.append(
                    "SOP retrieval unavailable; "
                    "safety decision remains unchanged."
                )

            if sources:

                lines.append(
                    "\nMatching SOP evidence "
                    "(exact retrieved excerpts):"
                )

                lines.extend(
                    f"[{source.chunk_id}] {source.excerpt}"
                    for source in sources
                )

            else:

                lines.append(
                    "No matching current SOP evidence "
                    "was retrieved."
                )

        return {
            "transaction_id": transaction_id,
            "answer_mode": "TRANSACTION",
            "message": "\n".join(lines),
            "sources": sources,
            "retry_decision": decision,
            "retrieval_query": retrieval_query,
            "retrieval_error_code": retrieval_error_code,
        }

    async def _account(
        self,
        account_id,
    ):

        balance = await asyncio.to_thread(
            self.account_service.get_balance,
            account_id,
        )

        if balance is None:

            message = (
                f"Account {account_id} was not found."
            )

        else:

            message = (
                f"Current balance for {account_id}:\n"
                f"Ledger: "
                f"{amount_text(balance.ledger_balance)} "
                f"{balance.currency}\n"
                f"Earmarked: "
                f"{amount_text(balance.earmarked_balance)} "
                f"{balance.currency}\n"
                f"Available: "
                f"{amount_text(balance.available_balance)} "
                f"{balance.currency}\n"
                "No payment has been authorized or executed."
            )

        return {
            "message": message,
            "answer_mode": "ACCOUNT",
            "account_id": account_id,
            "retry_decision": RetryDecision(
                reason_code="NO_PAYMENT_AUTHORIZATION",
                reason=(
                    "An account balance does not "
                    "authorize a payment."
                ),
            ),
        }

    async def _knowledge(
        self,
        query,
        code=None,
    ):

        # A policy error code does not establish
        # that an actual transaction failed.

        decision = decide_retry(
            "FAILED" if code else "UNKNOWN",
            code,
        )

        llm_used = False

        try:

            candidates = await asyncio.to_thread(
                self.rag_service.citations,
                query,
                error_code=code,
            )

        except Exception:

            logger.exception(
                "Knowledge retrieval unavailable"
            )

            candidates = []

        if candidates:

            # Preserve all matching evidence for
            # known banking error codes.

            if code:

                sources = candidates

            else:

                llm_used = True

                try:

                    ids = await self.llm_client.select_evidence(
                        query,
                        candidates,
                    )

                except Exception:

                    logger.warning(
                        "Evidence selection unavailable"
                    )

                    ids = []

                wanted = set(ids)

                sources = [
                    candidate
                    for candidate in candidates
                    if candidate.chunk_id in wanted
                ]

        else:

            sources = []

        if sources:

            message = (
                "General SOP evidence "
                "(not verified transaction facts):\n\n"
            )

            message += "\n\n".join(
                f"[{source.chunk_id}] {source.excerpt}"
                for source in sources
            )

        else:

            message = (
                "No relevant current SOP evidence was verified. "
                "Please provide an error code or transaction ID."
            )

        # Always retain conservative retry guidance.

        message += "\n\n" + decision.reason

        if (
            SENSITIVE.search(query)
            or code is not None
        ):

            message += (
                "\nRequired checks:\n"
                + "\n".join(
                    f"- {check}"
                    for check in decision.required_checks
                )
            )

        return {
            "answer_mode": "KNOWLEDGE",
            "message": message,
            "sources": sources,
            "retry_decision": decision,
            "llm_used": llm_used,
            "retrieval_query": query,
            "retrieval_error_code": code,
        }