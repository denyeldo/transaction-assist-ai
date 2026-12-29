from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class DocumentStatus(str, Enum):

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class DocumentIngestionRequest(BaseModel):

    tenant_id: str = Field(min_length=1, max_length=50)
    document_id: str = Field(min_length=1, max_length=100)
    version: int = Field(ge=1)


class KnowledgeDocument(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int
    tenant_id: str
    document_id: str
    version: int
    source: str
    file_type: str
    checksum: str
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    status: DocumentStatus
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class KnowledgeChunk(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int
    knowledge_document_id: int
    chunk_index: int
    content: str
    chunk_metadata: dict[str, Any]
    created_at: datetime


SearchMode = Literal[
    "vector",
    "keyword",
    "hybrid",
]

RerankerMethod = Literal[
    "heuristic",
    "cross_encoder",
]


class KnowledgeSearchRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=50)
    query: str = Field(min_length=1, max_length=4000)

    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.3, ge=-1, le=1)

    document_id: str | None = Field(
        default=None,
        max_length=100,
    )

    version: int | None = Field(
        default=None,
        ge=1,
    )

    error_code: str | None = Field(
        default=None,
        pattern=r"^[A-Z][A-Z0-9_]{0,99}$",
    )

    search_mode: SearchMode = "vector"

    candidate_k: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    rerank: bool = False

    reranker: RerankerMethod = "heuristic"

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):

        if not value.strip():
            raise ValueError("Query is blank")

        return value.strip()

    @model_validator(mode="after")
    def validate_version_filter(self):

        if self.version is not None and not self.document_id:
            raise ValueError("version requires document_id")

        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")

        if self.rerank and self.search_mode != "hybrid":
            raise ValueError("rerank requires hybrid search")

        if self.reranker == "cross_encoder" and not self.rerank:
            raise ValueError("cross_encoder requires rerank=true")

        return self


class KnowledgeSearchResult(BaseModel):

    chunk_id: int
    document_id: str
    version: int
    source: str
    chunk_index: int
    content: str

    similarity: float

    ranking_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None

    chunk_metadata: dict[str, Any]


class KnowledgeSearchResponse(BaseModel):

    query: str
    tenant_id: str
    embedding_model: str
    result_count: int

    results: list[KnowledgeSearchResult]

    search_mode: SearchMode = "vector"
    reranked: bool = False

    reranker: RerankerMethod | None = None

    reranker_model: str | None = None

    rerank_candidate_count: int | None = None