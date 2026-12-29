from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):

    conversation_id: str | None = None

    message: str = Field(
        min_length=1,
        max_length=4000,
    )


class Citation(BaseModel):

    chunk_id: int
    document_id: str
    version: int
    source: str
    chunk_index: int

    error_code: str | None = None
    page: int | None = None

    similarity: float
    excerpt: str


class RetryDecision(BaseModel):

    allowed: Literal[False] = False

    reason_code: str
    reason: str

    required_checks: list[str] = Field(
        default_factory=list
    )


class ChatResponse(BaseModel):

    conversation_id: str
    message: str
    provider: str
    model: str

    transaction_id: str | None = None
    account_id: str | None = None

    query_resolution: Literal[
        "DIRECT",
        "TRANSACTION_FOLLOWUP",
        "ACCOUNT_FOLLOWUP",
        "POLICY_REWRITE",
        "CLARIFICATION",
    ] = "DIRECT"

    resolved_topic: str | None = None

    retrieval_query: str | None = None

    retrieval_error_code: str | None = None

    answer_mode: Literal[
        "TRANSACTION",
        "ACCOUNT",
        "KNOWLEDGE",
        "CLARIFICATION",
    ]

    llm_used: bool = False

    sources: list[Citation] = Field(
        default_factory=list
    )

    retry_decision: RetryDecision | None = None