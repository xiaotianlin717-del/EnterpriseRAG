
import os
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class EmbeddingClientError(Exception):
    """Embedding 客户端异常"""
    pass


class EmbeddingClient:
    """BGE-M3 文本向量化客户端"""

    DIMENSION = 1024

    def __init__(
        self,
        model_name_or_path: str | None = None,
        device: str | None = None,
        batch_size: int = 4,
        max_length: int = 512,
    ):
        self.model_name_or_path = (
            model_name_or_path
            or os.getenv("BGE_M3_MODEL_PATH", "BAAI/bge-m3")
        )

        self.device = device or os.getenv(
            "BGE_M3_DEVICE", "cpu"
        )

        self.batch_size = batch_size
        self.max_length = max_length

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        if max_length <= 0:
            raise ValueError("max_length 必须大于 0")

        self.backend = os.getenv(
            "BGE_M3_BACKEND", "pytorch"
        ).strip().lower()

        try:
            if self.backend == "openvino":
                from backend.app.embedding.openvino_backend import (
                    OpenVINOEmbedding,
                )

                self.device = os.getenv(
                    "BGE_M3_OV_DEVICE", "GPU"
                ).strip().upper()

                self.model = OpenVINOEmbedding(
                    model_path=os.getenv(
                        "BGE_M3_OV_MODEL_PATH",
                        "models/openvino/bge-m3-dense-fp32/"
                        "openvino_model.xml",
                    ),
                    tokenizer_path=self.model_name_or_path,
                    device=self.device,
                    batch_size=self.batch_size,
                    max_length=self.max_length,
                )

            elif self.backend == "pytorch":
                self.model = BGEM3FlagModel(
                    self.model_name_or_path,
                    use_fp16=False,
                    devices=self.device,
                )

            else:
                raise ValueError(
                    f"Unsupported embedding backend: {self.backend}"
                )

        except Exception as exc:
            raise EmbeddingClientError(
                f"BGE-M3 模型加载失败：{exc}"
            ) from exc

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """批量将文本转换为 1024 维向量"""

        if not texts:
            return []

        text_list = list(texts)

        if any(
            not isinstance(text, str) or not text.strip()
            for text in text_list
        ):
            raise ValueError("输入文本必须为非空字符串")

        try:
            if self.backend == "openvino":
                self.model.batch_size = self.batch_size
                self.model.max_length = self.max_length
                return self.model.embed_texts(text_list)

            result = self.model.encode(
                text_list,
                batch_size=self.batch_size,
                max_length=self.max_length,
            )

            vectors = result["dense_vecs"]

            if vectors.ndim != 2:
                raise EmbeddingClientError(
                    "模型返回的向量维度异常"
                )

            if vectors.shape[0] != len(text_list):
                raise EmbeddingClientError(
                    "向量数量与输入文本数量不一致"
                )

            if vectors.shape[1] != self.DIMENSION:
                raise EmbeddingClientError(
                    f"向量维度异常：{vectors.shape[1]}"
                )

            return vectors.tolist()

        except EmbeddingClientError:
            raise

        except Exception as exc:
            raise EmbeddingClientError(
                f"文本向量化失败：{exc}"
            ) from exc
