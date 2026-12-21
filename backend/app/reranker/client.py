from threading import RLock

import os
import time
import logging
from math import isfinite
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv


# ==========================================
# 1. 项目环境配置
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


# ==========================================
# 2. CPU 推理线程配置
# ==========================================

CPU_THREADS = int(
    os.getenv("BGE_RERANKER_CPU_THREADS", "8")
)

if CPU_THREADS <= 0:
    raise ValueError("BGE_RERANKER_CPU_THREADS 必须大于 0")

os.environ.setdefault(
    "OMP_NUM_THREADS",
    str(CPU_THREADS),
)

os.environ.setdefault(
    "MKL_NUM_THREADS",
    str(CPU_THREADS),
)

os.environ.setdefault(
    "TOKENIZERS_PARALLELISM",
    "false",
)


# ==========================================
# 3. PyTorch 配置
# ==========================================

import torch

try:
    torch.set_num_threads(CPU_THREADS)
except RuntimeError:
    pass

try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass


from FlagEmbedding import FlagReranker


logger = logging.getLogger(__name__)


# ==========================================
# 4. 异常定义
# ==========================================

class RerankerClientError(Exception):
    """Reranker 客户端异常"""


# ==========================================
# 5. Reranker 客户端
# ==========================================

_RERANKER_SCORE_LOCK = RLock()


class RerankerClient:
    """
    BGE-Reranker-v2-m3 重排序客户端

    支持：
    1. CPU / CUDA 推理
    2. CPU 多线程优化
    3. 分批推理
    4. 动态配置 Batch Size
    5. 动态配置 Max Length
    6. 推理耗时监控
    """

    def __init__(
        self,
        model_name_or_path: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        backend: str | None = None,
        precision_hint: str | None = None,
    ):

        # ==================================
        # 模型路径
        # ==================================

        self.model_name_or_path = (
            model_name_or_path
            or os.getenv(
                "BGE_RERANKER_MODEL_PATH",
                "BAAI/bge-reranker-v2-m3",
            )
        )

        # ==================================
        # 推理设备
        # ==================================

        self.device = (
            device
            or os.getenv(
                "BGE_RERANKER_DEVICE",
                "cpu",
            )
        )

        # ==================================
        # Batch Size
        # ==================================

        self.batch_size = (
            batch_size
            if batch_size is not None
            else int(
                os.getenv(
                    "BGE_RERANKER_BATCH_SIZE",
                    "4",
                )
            )
        )

        # ==================================
        # 最大文本长度
        # ==================================

        self.max_length = (
            max_length
            if max_length is not None
            else int(
                os.getenv(
                    "BGE_RERANKER_MAX_LENGTH",
                    "256",
                )
            )
        )

        # ==================================
        # 参数校验
        # ==================================

        self.backend = (
            backend if backend is not None
            else os.getenv("BGE_RERANKER_BACKEND", "pytorch")
        ).strip().lower()

        if self.backend not in ("pytorch", "openvino"):
            raise ValueError("Unsupported reranker backend")

        if getattr(self, "backend", "pytorch") == "openvino":

            model_path = Path(
                model_name_or_path
                or os.getenv(
                    "BGE_RERANKER_OV_MODEL_PATH",
                    "models/openvino/bge-reranker-v2-m3-fp32",
                )
            )

            if not model_path.is_absolute():
                model_path = PROJECT_ROOT / model_path

            self.model_name_or_path = str(model_path)

            self.device = (
                device or os.getenv(
                    "BGE_RERANKER_OV_DEVICE", "GPU"
                )
            ).upper()

            if self.device not in ("CPU", "GPU"):
                raise ValueError("Invalid OpenVINO device")

            self.precision_hint = (
                precision_hint if precision_hint is not None
                else os.getenv(
                    "BGE_RERANKER_OV_PRECISION", "f32"
                )
            ).strip().lower()

            if self.precision_hint not in ("auto", "f32", "f16"):
                raise ValueError("Invalid OpenVINO precision")

            if self.max_length < 8:
                raise ValueError("Invalid OpenVINO max_length")

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size 必须大于 0"
            )

        if self.max_length <= 0:
            raise ValueError(
                "max_length 必须大于 0"
            )

        if (
            self.device.startswith("cuda")
            and not torch.cuda.is_available()
        ):
            raise RerankerClientError(
                "配置要求 CUDA，但当前 PyTorch 未检测到 CUDA"
            )

        # ==================================
        # 加载模型
        # ==================================

        logger.info(
            "[Reranker] 正在加载模型: %s",
            self.model_name_or_path,
        )

        start_time = time.perf_counter()

        try:

            if getattr(self, "backend", "pytorch") == "openvino":

                from backend.app.reranker.openvino_backend import (
                    OpenVINOReranker,
                )

                self.model = OpenVINOReranker(
                    model_path=self.model_name_or_path,
                    device=self.device,
                    precision_hint=(
                        None if self.precision_hint == "auto"
                        else self.precision_hint
                    ),
                )

            else:

                self.model = FlagReranker(
                    self.model_name_or_path,
                    use_fp16=self.device.startswith("cuda"),
                    devices=self.device,
                )

            logger.info(
                "Reranker backend=%s device=%s",
                self.backend,
                self.device,
            )

        except Exception as exc:

            raise RerankerClientError(
                f"BGE-Reranker 模型加载失败: {exc}"
            ) from exc

        elapsed = time.perf_counter() - start_time

        logger.info(
            "[Reranker] 模型加载完成 | "
            "耗时=%.2fs | "
            "设备=%s | "
            "线程=%s | "
            "Batch Size=%s | "
            "Max Length=%s",
            elapsed,
            self.device,
            torch.get_num_threads(),
            self.batch_size,
            self.max_length,
        )

    # ======================================
    # 6. 文档相关性评分
    # ======================================

    def compute_scores(
        self,
        query: str,
        documents: Sequence[str],
    ) -> list[float]:
        # OpenVINO has its own tokenizer lock and bounded
        # inference scheduler. PyTorch retains its global lock.
        if getattr(self, "backend", "pytorch") == "openvino":
            return self._compute_scores_unlocked(query, documents)
    
        with _RERANKER_SCORE_LOCK:
            return self._compute_scores_unlocked(query, documents)

    def _compute_scores_unlocked(
        self,
        query: str,
        documents: Sequence[str],
    ) -> list[float]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query 不能为空"
            )

        if not documents:
            return []

        if any(
            not isinstance(text, str) or not text.strip()
            for text in documents
        ):
            raise ValueError(
                "文档内容必须为非空字符串"
            )

        start_time = time.perf_counter()

        all_scores: list[float] = []

        try:

            # ==================================
            # 分批执行模型推理
            # ==================================

            pairs = [[query, doc] for doc in documents]

            scores = self.model.compute_score(
                pairs,
                batch_size=self.batch_size,
                max_length=self.max_length,
                normalize=True,
            )

            if hasattr(scores, "tolist"):
                scores = scores.tolist()

            if isinstance(scores, (int, float)):
                scores = [scores]

            all_scores = [float(s) for s in scores]

            if len(all_scores) != len(documents):
                raise RerankerClientError("Invalid score count")

            if not all(isfinite(s) for s in all_scores):
                raise RerankerClientError("Invalid scores")

            # ==================================
            # 推理耗时统计
            # ==================================

            elapsed = time.perf_counter() - start_time

            logger.info(
                "[Reranker] 推理完成 | "
                "docs=%d | "
                "batch_size=%d | "
                "max_length=%d | "
                "elapsed=%.3fs | "
                "device=%s",
                len(documents),
                self.batch_size,
                self.max_length,
                elapsed,
                self.device,
            )

            return all_scores

        except RerankerClientError:
            raise

        except Exception as exc:

            raise RerankerClientError(
                f"文档重排序失败: {exc}"
            ) from exc


# ==========================================
# 7. 全局单例
# ==========================================

@lru_cache(maxsize=1)
def get_reranker_client() -> RerankerClient:
    """
    获取全局 Reranker 单例

    避免重复加载模型，减少内存占用。
    """

    return RerankerClient()
