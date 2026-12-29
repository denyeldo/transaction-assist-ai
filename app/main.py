from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.clients.llm_client import LLMClient
from app.clients.embedding_client import EmbeddingClient

from app.config.settings import get_settings

from app.controllers.account_controller import (
    get_account_service,
    router as account_router,
)

from app.controllers.transaction_controller import (
    get_transaction_service,
    router as transaction_router,
)

from app.controllers.chat_controller import (
    router as chat_router,
)

from app.controllers.knowledge_controller import (
    router as knowledge_router,
)

from app.database.session import engine, get_db

from app.repositories.conversation_repository import (
    ConversationRepository,
)

from app.repositories.knowledge_repository import (
    KnowledgeRepository,
)

from app.services.chat_service import ChatService

from app.services.conversation_memory import (
    ConversationMemory,
)

from app.services.document_ingestion_service import (
    DocumentIngestionService,
)

from app.services.knowledge_search_service import (
    KnowledgeSearchService,
)

from app.services.rag_service import RAGService

from app.rag.document_loader import DocumentLoader
from app.rag.document_chunker import DocumentChunker

from app.tools.tool_executor import ToolExecutor


@asynccontextmanager
async def lifespan(app: FastAPI):

    settings = get_settings()

    llm_client = None

    try:

        transaction_service = get_transaction_service()

        account_service = get_account_service()

        embedding_client = EmbeddingClient(
            settings=settings,
        )

        knowledge_repository = KnowledgeRepository()

        document_loader = DocumentLoader()

        document_chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=100,
        )

        ingestion_service = DocumentIngestionService(
            repository=knowledge_repository,
            embedding_client=embedding_client,
            document_loader=document_loader,
            document_chunker=document_chunker,
        )

        knowledge_search_service = KnowledgeSearchService(
            repository=knowledge_repository,
            embedding_client=embedding_client,
        )

        rag_service = RAGService(
            knowledge_search_service=knowledge_search_service,
            tenant_id="BANK001",
        )

        tool_executor = ToolExecutor(
            transaction_service=transaction_service,
            account_service=account_service,
            rag_service=rag_service,
        )

        llm_client = LLMClient(
            settings=settings,
            tool_executor=tool_executor,
        )

        conversation_repository = ConversationRepository()

        memory = ConversationMemory(
            repository=conversation_repository,
            max_messages=10,
        )

        chat_service = ChatService(
            llm_client=llm_client,
            memory=memory,
            rag_service=rag_service,
        )

        # Register services in application state.

        app.state.ingestion_service = ingestion_service

        app.state.document_ingestion_service = ingestion_service

        app.state.knowledge_search_service = knowledge_search_service

        app.state.rag_service = rag_service

        app.state.chat_service = chat_service

        yield

    finally:

        try:

            if llm_client is not None:
                await llm_client.close()

        finally:

            engine.dispose()


app = FastAPI(
    title="TransactionAssist AI",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(transaction_router)
app.include_router(account_router)
app.include_router(chat_router)
app.include_router(knowledge_router)


@app.get("/health")
def health():

    return {
        "status": "UP",
        "application": "TransactionAssist AI",
    }


@app.get("/health/db")
def database_health(
    db: Session = Depends(get_db),
):

    try:

        db.execute(text("SELECT 1"))

        return {
            "status": "UP",
            "database": "PostgreSQL",
        }

    except SQLAlchemyError as exc:

        raise HTTPException(
            status_code=503,
            detail="Database unavailable",
        ) from exc