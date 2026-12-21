import json
import os
from threading import BoundedSemaphore, Lock

import numpy as np
import openvino as ov

from pathlib import Path

from backend.app.core.hf_tokenizer import load_local_tokenizer


class OpenVINOReranker:

    def __init__(self, model_path, device="GPU", precision_hint=None):

        self.model_path = Path(model_path)
        self.device = device

        config = json.loads(
            (self.model_path / "config.json").read_text(
                encoding="utf-8"
            )
        )

        if config["model_type"] != "xlm-roberta":
            raise ValueError("Unsupported model architecture")

        self.tokenizer = load_local_tokenizer(str(self.model_path))

        # Tokenizer backend access is protected independently.
        self._tokenizer_lock = Lock()

        # GPU inference concurrency is configurable.
        self.max_concurrent_requests = int(
            os.getenv(
                "BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS",
                "1",
            )
        )

        if self.max_concurrent_requests <= 0:
            raise ValueError(
                "BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS must be positive"
            )

        self._inference_semaphore = BoundedSemaphore(
            self.max_concurrent_requests
        )

        # Cache immutable tokenizer properties.
        self._pad_token_id = self.tokenizer.pad_token_id
        self._padding_side = self.tokenizer.padding_side

        self.core = ov.Core()

        self.compiled_model = self.core.compile_model(
            str(self.model_path / "openvino_model.xml"),
            self.device,
            config=(
                {"INFERENCE_PRECISION_HINT": precision_hint}
                if precision_hint else {}
            ),
        )

        self.input_types = {
            port.get_any_name(): port.get_element_type().get_type_name()
            for port in self.compiled_model.inputs
        }

    def encode_pairs(
        self,
        sentence_pairs,
        max_length=256,
        query_max_length=None,
    ):
        if query_max_length is None:
            query_max_length = max_length * 3 // 4
    
        if not 0 < query_max_length <= max_length - 4:
            raise ValueError("Invalid query_max_length")
    
        queries = [pair[0] for pair in sentence_pairs]
        passages = [pair[1] for pair in sentence_pairs]
    
        # Only tokenizer operations hold this lock.
        with self._tokenizer_lock:
            query_ids = self.tokenizer(
                queries,
                add_special_tokens=False,
                truncation=True,
                max_length=query_max_length,
            )["input_ids"]
    
            passage_ids = self.tokenizer(
                passages,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
    
            cls_id = self.tokenizer.cls_token_id
            sep_id = self.tokenizer.sep_token_id
            truncation_side = self.tokenizer.truncation_side
    
        encoded = []
    
        for q_ids, d_ids in zip(query_ids, passage_ids):
            available = max_length - len(q_ids) - 4
    
            if available < 0:
                raise ValueError("Query exceeds token budget")
    
            if available == 0:
                d_ids = []
            elif truncation_side == "left":
                d_ids = d_ids[-available:]
            else:
                d_ids = d_ids[:available]
    
            ids = (
                [cls_id]
                + q_ids
                + [sep_id, sep_id]
                + d_ids
                + [sep_id]
            )
    
            encoded.append(ids)
    
        return encoded

    def make_batch(self, rows):

        width = max(map(len, rows))

        input_ids = np.full(
            (len(rows), width),
            self._pad_token_id,
            dtype=np.int64,
        )

        attention_mask = np.zeros(
            (len(rows), width),
            dtype=np.int64,
        )

        for index, row in enumerate(rows):

            if self._padding_side == "left":
                input_ids[index, -len(row):] = row
                attention_mask[index, -len(row):] = 1
            else:
                input_ids[index, :len(row)] = row
                attention_mask[index, :len(row)] = 1

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.zeros_like(input_ids),
        }

        result = {}

        for name, element_type in self.input_types.items():

            if name not in inputs:
                raise RuntimeError(
                    f"Unsupported model input: {name}"
                )

            if element_type not in ("i64", "i32"):
                raise RuntimeError(
                    f"Unsupported input type: {element_type}"
                )

            dtype = (
                np.int64 if element_type == "i64"
                else np.int32
            )

            result[name] = inputs[name].astype(
                dtype,
                copy=False,
            )

        return result

    def compute_score(
        self,
        sentence_pairs,
        batch_size=4,
        max_length=256,
        normalize=True,
        query_max_length=None,
    ):
        if batch_size <= 0:
            raise ValueError("Invalid batch size")
    
        if not sentence_pairs:
            return []
    
        rows = self.encode_pairs(
            sentence_pairs,
            max_length,
            query_max_length,
        )
    
        order = np.argsort([-len(row) for row in rows])
        sorted_rows = [rows[i] for i in order]
    
        batch_rows = [
            sorted_rows[start:start + batch_size]
            for start in range(0, len(rows), batch_size)
        ]
    
        # Prepare CPU inputs before acquiring a GPU slot.
        batches = [
            self.make_batch(batch)
            for batch in batch_rows
        ]
    
        scores = []
    
        # Each concurrent invocation owns its InferRequest.
        with self._inference_semaphore:
            request = self.compiled_model.create_infer_request()
    
            for inputs, batch in zip(batches, batch_rows):
                request.infer(inputs)
    
                logits = np.array(
                    request.get_output_tensor(0).data,
                    copy=True,
                ).reshape(-1)
    
                if len(logits) != len(batch):
                    raise RuntimeError("Invalid output shape")
    
                scores.extend(logits.tolist())
    
        scores = np.asarray(
            scores,
            dtype=np.float64,
        )[np.argsort(order)]
    
        if not np.isfinite(scores).all():
            raise RuntimeError("Invalid inference scores")
    
        if normalize:
            scores = 1.0 / (
                1.0 + np.exp(-np.clip(scores, -700, 700))
            )
    
        return scores.tolist()

