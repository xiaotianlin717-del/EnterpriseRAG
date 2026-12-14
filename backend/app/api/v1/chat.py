
from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_llm_client
from backend.app.core.logger import get_logger
from backend.app.llm.client import LLMClient
from backend.app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    TokenUsage,
)


router = APIRouter(prefix="/chat", tags=["Chat"])

logger = get_logger("api.chat")


@router.post(
    "/completions",
    response_model=ChatResponse,
)
async def chat_completion(
    request: ChatRequest,
    llm: LLMClient = Depends(get_llm_client),
):
    """大模型聊天接口"""

    response = await llm.chat(
        messages=[
            message.model_dump()
            for message in request.messages
        ],
        temperature=request.temperature,
    )

    logger.info(
        "Chat completed | model=%s | tokens=%s",
        response.model,
        response.total_tokens,
    )

    return ChatResponse(
        content=response.content,
        model=response.model,
        usage=TokenUsage(
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
        ),
    )
