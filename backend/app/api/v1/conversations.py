from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_active_user
from backend.app.db.session import get_db
from backend.app.db.crud.conversation import (
    count_conversations_by_user,
    create_conversation,
    delete_conversation,
    get_conversation_by_id,
    get_conversations_by_user,
    update_conversation,
)
from backend.app.db.crud.message import (
    count_messages_by_conversation,
    get_messages_by_conversation,
)
from backend.app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdateRequest,
)
from backend.app.schemas.message import MessageListResponse


router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
)


def _get_owned_conversation(
    db: Session,
    conversation_id: int,
    user_id: int,
):
    conversation = get_conversation_by_id(
        db=db,
        conversation_id=conversation_id,
        user_id=user_id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    return conversation


@router.post(
    "/",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation_endpoint(
    request: ConversationCreateRequest,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    title = request.title.strip()

    if not title:
        raise HTTPException(
            status_code=422,
            detail="会话标题不能为空",
        )

    try:
        conversation = create_conversation(
            db=db,
            user_id=current_user.id,
            title=title,
        )
        db.commit()
        db.refresh(conversation)
        return conversation
    except Exception:
        db.rollback()
        raise


@router.get(
    "/",
    response_model=ConversationListResponse,
)
def list_conversations_endpoint(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    items = get_conversations_by_user(
        db=db,
        user_id=current_user.id,
        skip=skip,
        limit=limit,
    )

    total = count_conversations_by_user(
        db=db,
        user_id=current_user.id,
    )

    return {
        "items": items,
        "total": total,
    }


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
)
def get_conversation_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    conversation = _get_owned_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )

    messages = get_messages_by_conversation(
        db=db,
        conversation_id=conversation.id,
        skip=0,
        limit=1000,
    )

    return {
        "id": conversation.id,
        "user_id": conversation.user_id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "messages": messages,
    }


@router.get(
    "/{conversation_id}/messages",
    response_model=MessageListResponse,
)
def list_conversation_messages_endpoint(
    conversation_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    conversation = _get_owned_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )

    messages = get_messages_by_conversation(
        db=db,
        conversation_id=conversation.id,
        skip=skip,
        limit=limit,
    )

    total = count_messages_by_conversation(
        db=db,
        conversation_id=conversation.id,
    )

    return {
        "items": messages,
        "total": total,
    }


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
def update_conversation_endpoint(
    conversation_id: int,
    request: ConversationUpdateRequest,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    conversation = _get_owned_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )

    title = request.title.strip()

    if not title:
        raise HTTPException(
            status_code=422,
            detail="会话标题不能为空",
        )

    try:
        conversation = update_conversation(
            db=db,
            conversation=conversation,
            update_data={"title": title},
        )
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(conversation)
        return conversation
    except Exception:
        db.rollback()
        raise


@router.delete("/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    conversation = _get_owned_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )

    try:
        delete_conversation(
            db=db,
            conversation=conversation,
        )
        db.commit()
        return {"detail": "Conversation deleted successfully"}
    except Exception:
        db.rollback()
        raise
