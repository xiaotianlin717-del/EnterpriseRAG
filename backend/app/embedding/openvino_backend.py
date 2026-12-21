from threading import RLock
from pathlib import Path
from typing import Sequence

import numpy as np
import openvino as ov
import openvino.properties.hint as hints

from backend.app.core.hf_tokenizer import load_local_tokenizer


class OpenVINOEmbedding:

    DIMENSION = 1024

    def __init__(
        self,
        model_path="models/openvino/bge-m3-dense-fp32/openvino_model.xml",
        tokenizer_path="BAAI/bge-m3",
        device="GPU",
        batch_size=4,
        max_length=512,
    ):
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("Invalid batch_size or max_length")

        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._inference_lock = RLock()

        self.tokenizer = load_local_tokenizer(tokenizer_path, use_fast=False)

        path = Path(model_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        self.core = ov.Core()

        config = {}

        if device == "GPU":
            config[hints.inference_precision] = ov.Type.f32

        self.compiled = self.core.compile_model(
            str(path),
            device,
            config,
        )

        self.actual_precision = str(
            self.compiled.get_property(
                hints.inference_precision
            )
        )

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        # Protect the shared tokenizer, compiled model and output buffers.
        with self._inference_lock:
            return self._embed_texts_unlocked(texts)

    def _embed_texts_unlocked(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        items = list(texts)

        if any(
            not isinstance(item, str) or not item.strip()
            for item in items
        ):
            raise ValueError("输入文本必须为非空字符串")

        vectors = []

        for offset in range(0, len(items), self.batch_size):

            batch = items[offset:offset + self.batch_size]

            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )

            inputs = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }

            result = self.compiled(inputs)

            output = np.asarray(
                result[self.compiled.output(0)],
                dtype=np.float32,
            )

            if output.shape != (len(batch), self.DIMENSION):
                raise RuntimeError(
                    f"Unexpected vector shape: {output.shape}"
                )

            if not np.all(np.isfinite(output)):
                raise RuntimeError("Embedding contains non-finite values")

            vectors.extend(output.tolist())

        return vectors
