
from pathlib import Path
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
)

from sqlalchemy.orm import Session

from backend.app.services.document_ingestion import (
    process_document,
    DocumentIngestionError,
)


from backend.app.api.dependencies import (
    get_current_active_user,
)

from backend.app.db.session import get_db

from backend.app.db.crud.document import (
    create_document,
    get_document_by_id,
    get_documents_by_user,
    delete_document,
    count_documents_by_user,
)

from backend.app.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


# ==========================================
# 文件配置
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}

MAX_FILE_SIZE = 20 * 1024 * 1024

CHUNK_SIZE = 1024 * 1024


# ==========================================
# 上传文档
# ==========================================

@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=201,
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    """上传知识库文档"""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required",
        )

    original_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    file_extension = Path(
        original_filename
    ).suffix.lower()

    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type",
        )

    stored_filename = (
        f"{uuid4().hex}{file_extension}"
    )

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    storage_path = UPLOAD_DIR / stored_filename

    file_size = 0

    try:

        with storage_path.open("wb") as destination:

            while True:

                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds 20 MB limit",
                    )

                destination.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty file is not allowed",
            )

        document = create_document(
            db=db,
            user_id=current_user.id,
            original_filename=original_filename[:255],
            stored_filename=stored_filename,
            storage_path=str(storage_path),
            file_extension=file_extension,
            content_type=file.content_type,
            file_size=file_size,
        )

        return document

    except Exception:

        db.rollback()

        storage_path.unlink(missing_ok=True)

        raise

    finally:

        await file.close()


# ==========================================
# 获取文档列表
# ==========================================

@router.get(
    "/",
    response_model=DocumentListResponse,
)
def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    """获取当前用户的文档列表"""

    documents = get_documents_by_user(
        db=db,
        user_id=current_user.id,
        skip=skip,
        limit=limit,
    )

    total = count_documents_by_user(
        db=db,
        user_id=current_user.id,
    )

    return {
        "items": documents,
        "total": total,
    }


# ==========================================
# 获取文档详情
# ==========================================

@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    """获取文档详情"""

    document = get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    return document


# ==========================================
# 删除文档
# ==========================================

@router.delete("/{document_id}")
def remove_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    """删除文档"""

    document = get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    storage_path = Path(
        document.storage_path
    )

    delete_document(
        db=db,
        document=document,
    )

    # 删除原始文件
    storage_path.unlink(missing_ok=True)

    return {
        "detail": "Document deleted successfully"
    }


# ==========================================
# 手动触发文档处理
# ==========================================

@router.post("/{document_id}/process")
def process_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_active_user),
):
    """解析、切分并保存文档文本块"""

    # 1. 查询文档并验证归属
    document = get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    # 2. 执行自动入库
    try:

        result = process_document(
            db=db,
            document=document,
        )

        return result

    except DocumentIngestionError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
