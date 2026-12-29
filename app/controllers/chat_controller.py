from fastapi import APIRouter, Depends, HTTPException, Request

from openai import APITimeoutError, APIConnectionError, APIStatusError

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, service: ChatService = Depends(get_chat_service)):

    try:
        return await service.chat(request)

    except APITimeoutError as e:
        raise HTTPException(status_code=504, detail="LLM request timed out") from e

    except APIConnectionError as e:
        raise HTTPException(status_code=503, detail="LLM provider unavailable") from e

    except APIStatusError as e:
        raise HTTPException(
            status_code=502, detail="LLM provider returned an error"
        ) from e

    except ValueError as e:
        raise HTTPException(status_code=502, detail="Invalid response from LLM") from e
