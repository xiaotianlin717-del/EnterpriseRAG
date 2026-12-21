# EnterpriseRAG backend image.
# NOTE: model weights (models/openvino ~5GB) are NOT baked into the image.
# Mount them at runtime, e.g. -v ./models:/app/models:ro
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    BGE_M3_BACKEND=openvino \
    BGE_M3_OV_MODEL_PATH=models/openvino/bge-m3-dense-fp32/openvino_model.xml \
    BGE_RERANKER_BACKEND=openvino \
    BGE_RERANKER_OV_MODEL_PATH=models/openvino/bge-reranker-v2-m3-fp32 \
    BGE_RERANKER_OV_DEVICE=CPU

WORKDIR /app

COPY requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt

COPY backend ./backend
COPY .env.example ./.env.example

EXPOSE 8000

# Default to CPU device in generic containers. Override BGE_*_OV_DEVICE=GPU
# on hosts with a supported OpenVINO GPU runtime (e.g. Linux + intel-opencl).
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
