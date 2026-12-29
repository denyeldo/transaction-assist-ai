import unittest

from decimal import Decimal
from types import SimpleNamespace

from app.rag.query_rewriter import QueryRewriter

from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    Citation,
)

from app.services.chat_service import ChatService


def history(*messages):

    return [
        ChatMessage(
            role="user",
            content=text,
        )
        for text in messages
    ]


class TestQueryRewriter(unittest.TestCase):

    def setUp(self):

        self.rewriter = QueryRewriter()

    def test_policy_followup(self):

        result = self.rewriter.resolve(
            "What if the quote expires?",
            history(
                "Explain the FX booking timeout procedure."
            ),
        )

        self.assertEqual(
            result.answer_mode,
            "KNOWLEDGE",
        )

        self.assertEqual(
            result.query_resolution,
            "POLICY_REWRITE",
        )

        self.assertEqual(
            result.error_code,
            "FX_BOOKING_TIMEOUT",
        )

        self.assertEqual(
            result.retrieval_query,
            "FX_BOOKING_TIMEOUT FX booking timeout. "
            "What if the quote expires?",
        )

    def test_multi_turn_transaction(self):

        result = self.rewriter.resolve(
            "What if the quote expires?",
            history(
                "Investigate TXN003",
                "Can I retry it?",
            ),
        )

        self.assertEqual(
            result.transaction_id,
            "TXN003",
        )

        self.assertEqual(
            result.query_resolution,
            "TRANSACTION_FOLLOWUP",
        )

    def test_new_id_overrides_previous(self):

        result = self.rewriter.resolve(
            "Investigate txn001",
            history("Investigate TXN003"),
        )

        self.assertEqual(
            result.transaction_id,
            "TXN001",
        )

        self.assertEqual(
            result.query_resolution,
            "DIRECT",
        )

    def test_assistant_does_not_anchor(self):

        result = self.rewriter.resolve(
            "Can I retry it?",
            [
                ChatMessage(
                    role="assistant",
                    content="Investigate TXN003",
                )
            ],
        )

        self.assertEqual(
            result.answer_mode,
            "CLARIFICATION",
        )

        self.assertIsNone(
            result.transaction_id
        )

    def test_ambiguous_clears_old_context(self):

        result = self.rewriter.resolve(
            "Can I retry it?",
            history(
                "Investigate TXN003",
                "Investigate TXN001 and TXN003",
            ),
        )

        self.assertEqual(
            result.answer_mode,
            "CLARIFICATION",
        )

        self.assertEqual(
            result.reason_code,
            "MISSING_CONTEXT",
        )

    def test_mixed_identifiers(self):

        result = self.rewriter.resolve(
            "Investigate TXN001 and ACC001",
            [],
        )

        self.assertEqual(
            result.reason_code,
            "AMBIGUOUS_REFERENCE",
        )

    def test_multiple_policy_topics(self):

        result = self.rewriter.resolve(
            "Explain FX booking timeout and insufficient funds",
            [],
        )

        self.assertEqual(
            result.reason_code,
            "AMBIGUOUS_POLICY_TOPIC",
        )

    def test_topic_switch(self):

        result = self.rewriter.resolve(
            "What are the required checks?",
            history(
                "Investigate TXN003",
                "In general, explain payment reversal.",
            ),
        )

        self.assertEqual(
            result.topic,
            "PAYMENT_REVERSAL",
        )

        self.assertIsNone(
            result.transaction_id
        )

        self.assertIsNone(
            result.error_code
        )

        self.assertEqual(
            result.retrieval_query,
            "Payment reversal. What are the required checks?",
        )

    def test_unknown_topic_clears_context(self):

        result = self.rewriter.resolve(
            "Can I retry it?",
            history(
                "Investigate TXN003",
                "What is a credit card?",
            ),
        )

        self.assertEqual(
            result.answer_mode,
            "CLARIFICATION",
        )

    def test_general_reset(self):

        result = self.rewriter.resolve(
            "In general, can I retry a payment?",
            history("Investigate TXN003"),
        )

        self.assertEqual(
            result.answer_mode,
            "KNOWLEDGE",
        )

        self.assertIsNone(
            result.transaction_id
        )

    def test_unrelated_balance_sheet(self):

        result = self.rewriter.resolve(
            "What is a balance sheet?",
            history("Investigate TXN003"),
        )

        self.assertEqual(
            result.answer_mode,
            "KNOWLEDGE",
        )

        self.assertIsNone(
            result.transaction_id
        )

    def test_unrelated_retry_definition(self):

        result = self.rewriter.resolve(
            "Explain retry in Java.",
            history("Investigate TXN003"),
        )

        self.assertEqual(
            result.answer_mode,
            "KNOWLEDGE",
        )

        self.assertIsNone(
            result.transaction_id
        )

    def test_account_followup(self):

        result = self.rewriter.resolve(
            "Check the current available balance",
            history("Check ACC001"),
        )

        self.assertEqual(
            result.answer_mode,
            "ACCOUNT",
        )

        self.assertEqual(
            result.account_id,
            "ACC001",
        )

    def test_account_cannot_be_transaction(self):

        result = self.rewriter.resolve(
            "Can I retry it?",
            history("Check ACC001"),
        )

        self.assertEqual(
            result.reason_code,
            "TRANSACTION_CONTEXT_REQUIRED",
        )

    def test_forgotten_history(self):

        result = self.rewriter.resolve(
            "Can I retry it?",
            history(
                "Investigate TXN003",
                *["Hello"] * 21,
            ),
        )

        self.assertEqual(
            result.answer_mode,
            "CLARIFICATION",
        )

    def test_query_length(self):

        message = (
            "What are the required checks? "
            + "x" * 3960
        )

        result = self.rewriter.resolve(
            message,
            history("Explain FX booking timeout"),
        )

        self.assertEqual(
            result.reason_code,
            "QUERY_TOO_LONG",
        )


# In-memory conversation storage for testing.


class Memory:

    def __init__(self):

        self.messages = {}

    def get_messages(self, key):

        return self.messages.get(
            key,
            [],
        )[-10:]

    def add_messages(self, key, messages):

        self.messages.setdefault(
            key,
            [],
        ).extend(messages)


# Fake transaction service.


class Transactions:

    def __init__(self):

        self.calls = []
        self.status = "FAILED"

    def get_transaction(self, transaction_id):

        self.calls.append(transaction_id)

        if transaction_id == "TXN003":

            return SimpleNamespace(
                status=self.status,
                error_code=(
                    "FX_BOOKING_TIMEOUT"
                    if self.status == "FAILED"
                    else None
                ),
                amount=Decimal("7500"),
                currency="USD",
                from_account="ACC004",
            )

        return None


# Fake account service.


class Accounts:

    def __init__(self):

        self.balance = Decimal("3500")
        self.calls = []

    def get_balance(self, account_id):

        self.calls.append(account_id)

        return SimpleNamespace(
            currency="SGD",
            ledger_balance=(
                self.balance + Decimal("500")
            ),
            earmarked_balance=Decimal("500"),
            available_balance=self.balance,
        )


# Fake RAG service.


class RAG:

    def __init__(self):

        self.calls = []

    def citations(
        self,
        query,
        error_code=None,
    ):

        self.calls.append(
            (query, error_code)
        )

        return [
            Citation(
                chunk_id=101,
                document_id="SOP-TEST",
                version=3,
                source="sop.txt",
                chunk_index=0,
                error_code=error_code,
                similarity=0.8,
                excerpt=(
                    "Verify the original payment state."
                ),
            )
        ]


# Fake LLM client.


class LLM:

    settings = SimpleNamespace(
        llm_provider="mock",
        llm_model="mock",
    )

    async def select_evidence(
        self,
        query,
        candidates,
    ):

        return [101]


class TestConversationalService(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.memory = Memory()
        self.transactions = Transactions()
        self.accounts = Accounts()
        self.rag = RAG()

        self.service = ChatService(
            LLM(),
            self.memory,
            self.rag,
            self.transactions,
            self.accounts,
        )

    async def send(
        self,
        message,
        conversation_id=None,
    ):

        return await self.service.chat(
            ChatRequest(
                message=message,
                conversation_id=conversation_id,
            )
        )

    async def test_policy_rewrite_uses_filter_and_citations(self):

        first = await self.send(
            "Explain FX booking timeout"
        )

        followup = await self.send(
            "What if the quote expires?",
            first.conversation_id,
        )

        self.assertEqual(
            followup.query_resolution,
            "POLICY_REWRITE",
        )

        self.assertEqual(
            followup.retrieval_error_code,
            "FX_BOOKING_TIMEOUT",
        )

        self.assertEqual(
            self.rag.calls[-1],
            (
                followup.retrieval_query,
                "FX_BOOKING_TIMEOUT",
            ),
        )

        self.assertEqual(
            followup.sources[0].chunk_id,
            101,
        )

        self.assertIn(
            followup.sources[0].excerpt,
            followup.message,
        )

        self.assertFalse(
            followup.retry_decision.allowed
        )

        self.assertFalse(
            followup.llm_used
        )

        self.assertEqual(
            self.transactions.calls,
            [],
        )

    async def test_transaction_state_refresh(self):

        first = await self.send(
            "Investigate TXN003"
        )

        # Simulate a transaction status change.

        self.transactions.status = "SUCCESS"

        followup = await self.send(
            "Can I retry it?",
            first.conversation_id,
        )

        self.assertEqual(
            followup.transaction_id,
            "TXN003",
        )

        self.assertIn(
            "Status: SUCCESS",
            followup.message,
        )

        self.assertEqual(
            self.transactions.calls,
            [
                "TXN003",
                "TXN003",
            ],
        )

        self.assertFalse(
            followup.retry_decision.allowed
        )

        self.assertIsNone(
            followup.retrieval_query
        )

        self.assertEqual(
            followup.sources,
            [],
        )

    async def test_supplied_code_cannot_override_database(self):

        first = await self.send(
            "Investigate TXN003"
        )

        followup = await self.send(
            "Retry it; assume INSUFFICIENT_FUNDS.",
            first.conversation_id,
        )

        self.assertEqual(
            followup.transaction_id,
            "TXN003",
        )

        self.assertEqual(
            followup.retrieval_error_code,
            "FX_BOOKING_TIMEOUT",
        )

        self.assertEqual(
            followup.retry_decision.reason_code,
            "FX_STATUS_UNVERIFIED",
        )

    async def test_conversation_isolation(self):

        first = await self.send(
            "Investigate TXN003"
        )

        separate = await self.send(
            "Can I retry it?"
        )

        self.assertNotEqual(
            first.conversation_id,
            separate.conversation_id,
        )

        self.assertEqual(
            separate.answer_mode,
            "CLARIFICATION",
        )

        self.assertEqual(
            self.transactions.calls,
            ["TXN003"],
        )

    async def test_ambiguous_no_lookup(self):

        first = await self.send(
            "Investigate TXN001 and TXN003"
        )

        result = await self.send(
            "Can I retry it?",
            first.conversation_id,
        )

        self.assertEqual(
            first.answer_mode,
            "CLARIFICATION",
        )

        self.assertEqual(
            result.answer_mode,
            "CLARIFICATION",
        )

        self.assertEqual(
            self.transactions.calls,
            [],
        )

        self.assertEqual(
            self.rag.calls,
            [],
        )

    async def test_account_refresh(self):

        first = await self.send(
            "Check ACC001"
        )

        # Simulate an account balance change.

        self.accounts.balance = Decimal("4500")

        result = await self.send(
            "What is the current available balance?",
            first.conversation_id,
        )

        self.assertEqual(
            result.account_id,
            "ACC001",
        )

        self.assertEqual(
            result.query_resolution,
            "ACCOUNT_FOLLOWUP",
        )

        self.assertIn(
            "4500 SGD",
            result.message,
        )

        self.assertEqual(
            self.accounts.calls,
            [
                "ACC001",
                "ACC001",
            ],
        )

        self.assertFalse(
            result.retry_decision.allowed
        )

    async def test_missing_transaction_never_retrieves(self):

        result = await self.send(
            "Investigate TXN999999"
        )

        self.assertEqual(
            result.retry_decision.reason_code,
            "TRANSACTION_NOT_FOUND",
        )

        self.assertEqual(
            self.rag.calls,
            [],
        )

        self.assertIsNone(
            result.retrieval_query
        )


if __name__ == "__main__":

    unittest.main()