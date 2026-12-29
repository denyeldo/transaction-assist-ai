import asyncio

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)

from pydantic import ValidationError

from app.rag.cross_encoder_reranker import (
    RerankerUnavailableError,
)

from app.schemas.knowledge import (
    DocumentIngestionRequest,
    KnowledgeDocument,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)

from app.services.document_ingestion_service import (
    DocumentIngestionService,
    DuplicateDocumentError,
)

from app.services.knowledge_search_service import (
    KnowledgeRevisionChangedError,
)


router = APIRouter(
    prefix="/api/v1/knowledge",
    tags=["Knowledge"],
)


# -----------------------------------------------------
# Document ingestion
# -----------------------------------------------------

@router.post(
    "/documents",
    response_model=KnowledgeDocument,
    status_code=201,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = Form(...),
    document_id: str = Form(...),
    version: int = Form(...),
):

    try:

        details = DocumentIngestionRequest(
            tenant_id=tenant_id,
            document_id=document_id,
            version=version,
        )

        content = await file.read(
            DocumentIngestionService.MAX_FILE_SIZE + 1
        )

        return await asyncio.to_thread(
            request.app.state.document_ingestion_service.ingest,
            details,
            file.filename or "",
            content,
        )

    except DuplicateDocumentError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except (ValueError, ValidationError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    finally:

        await file.close()


# -----------------------------------------------------
# Knowledge search
# -----------------------------------------------------

@router.post(
    "/search",
    response_model=KnowledgeSearchResponse,
)
async def search_knowledge(
    request: Request,
    body: KnowledgeSearchRequest,

    use_cache: bool = Query(
        default=True,
        description=(
            "Enable embedding and retrieval caching"
        ),
    ),
):

    try:

        return await asyncio.to_thread(
            request.app.state.knowledge_search_service.search,
            body,
            use_cache=use_cache,
        )

    except RerankerUnavailableError as exc:

        raise HTTPException(
            status_code=503,
            detail="Cross-encoder unavailable",
        ) from exc

    except KnowledgeRevisionChangedError as exc:

        raise HTTPException(
            status_code=503,
            detail=(
                "Knowledge base changed during retrieval. "
                "Please repeat the search."
            ),
        ) from exc


# -----------------------------------------------------
# Cache statistics
# -----------------------------------------------------

@router.get("/cache/stats")
async def cache_statistics(
    request: Request,
):

    service = (
        request.app.state.knowledge_search_service
    )

    return await asyncio.to_thread(
        service.cache_stats
    )