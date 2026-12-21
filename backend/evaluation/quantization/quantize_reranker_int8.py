import gc
import json
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import nncf
import numpy as np
import openvino as ov
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data" / "enterprise_rag.db"

FP32_DIR = (
    ROOT / "models/openvino/bge-reranker-v2-m3-fp32"
)

INT8_DIR = (
    ROOT / "models/openvino/bge-reranker-v2-m3-int8"
)

USER_ID = 1
MAX_LENGTH = 256
MAX_CHUNKS = 300

QUERIES = [
    "请检索与企业项目依赖、安装和版本配置有关的信息。",
    "该知识片段涉及哪些 Python 包或运行环境？",
    "请识别知识片段中的技术组件和配置信息。",
]


def load_chunks():
    """从当前用户的 SQLite 知识库读取真实 Chunk。"""
    conn = sqlite3.connect(DB_PATH)

    try:
        rows = conn.execute("""
            SELECT dc.id, dc.content
            FROM document_chunks dc
            JOIN documents d
                ON dc.document_id = d.id
            WHERE d.user_id = ?
              AND TRIM(COALESCE(dc.content, '')) <> ''
            ORDER BY dc.id
            LIMIT ?
        """, (USER_ID, MAX_CHUNKS)).fetchall()

        return rows
    finally:
        conn.close()


def build_calibration_data(tokenizer, rows, input_names):
    """构建 Query-Chunk 配对校准数据。"""
    samples = []

    for chunk_id, content in rows:
        for query in QUERIES:
            encoded = tokenizer(
                query,
                content,
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="np",
            )

            item = {}

            for name in ("input_ids", "attention_mask"):
                if name in input_names:
                    item[name] = np.asarray(
                        encoded[name],
                        dtype=np.int64,
                    )

            missing = input_names - item.keys()

            if missing:
                raise RuntimeError(
                    f"模型输入缺失: {missing}"
                )

            samples.append(item)

    return samples


def main():
    start_time = time.perf_counter()

    print("=" * 60)
    print("EnterpriseRAG BGE Reranker INT8 Quantization")
    print("=" * 60)

    print("NNCF:", nncf.__version__)
    print("OpenVINO:", ov.__version__)

    core = ov.Core()

    print("Available devices:", core.available_devices)

    if "GPU" not in core.available_devices:
        raise RuntimeError("OpenVINO GPU 不可用")

    if not (FP32_DIR / "openvino_model.xml").exists():
        raise FileNotFoundError("FP32 OpenVINO 模型不存在")

    # 1. 加载真实知识库数据
    rows = load_chunks()

    if not rows:
        raise RuntimeError("当前用户没有可用 Chunk")

    print("\n真实 Chunk 数量:", len(rows))

    # 2. 加载 Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(FP32_DIR),
            local_files_only=True,
            fix_mistral_regex=True,
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(
            str(FP32_DIR),
            local_files_only=True,
        )

    # 3. 读取 FP32 模型
    print("\n加载 FP32 OpenVINO 模型...")

    model = core.read_model(
        str(FP32_DIR / "openvino_model.xml")
    )

    input_names = {
        port.get_any_name()
        for port in model.inputs
    }

    print("模型输入:", input_names)

    # 4. 构建校准数据
    print("\n构建校准数据...")

    calibration_data = build_calibration_data(
        tokenizer,
        rows,
        input_names,
    )

    print("校准样本数量:", len(calibration_data))

    dataset = nncf.Dataset(calibration_data)

    # 5. 执行 NNCF INT8 PTQ
    print("\n开始 INT8 量化...")

    INT8_DIR.mkdir(parents=True, exist_ok=True)

    quantized_model = nncf.quantize(
        model,
        dataset,
        preset=nncf.QuantizationPreset.PERFORMANCE,
        target_device=nncf.parameters.TargetDevice.GPU,
        subset_size=len(calibration_data),
    )

    print("\n量化完成，保存模型...")

    output_xml = INT8_DIR / "openvino_model.xml"

    ov.save_model(
        quantized_model,
        str(output_xml),
        compress_to_fp16=False,
    )

    # 6. 复制 Tokenizer 和配置
    copy_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
    ]

    for filename in copy_files:
        source = FP32_DIR / filename

        if source.exists():
            shutil.copy2(
                source,
                INT8_DIR / filename,
            )

    # 7. 保存报告
    files = [
        output_xml,
        INT8_DIR / "openvino_model.bin",
    ]

    model_size = sum(
        path.stat().st_size
        for path in files
        if path.exists()
    )

    report = {
        "model": "BAAI/bge-reranker-v2-m3",
        "precision": "INT8",
        "quantization": "NNCF PTQ",
        "target_device": "GPU",
        "nncf_version": nncf.__version__,
        "openvino_version": ov.__version__,
        "user_id": USER_ID,
        "chunk_count": len(rows),
        "calibration_sample_count": len(calibration_data),
        "max_length": MAX_LENGTH,
        "model_size_mb": round(
            model_size / 1024 / 1024,
            2,
        ),
        "model_directory": str(INT8_DIR),
        "completed_at": datetime.now().isoformat(),
    }

    report_path = (
        ROOT
        / "backend/evaluation/performance_results"
        / "int8_quantization_report.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("INT8 QUANTIZATION FINISHED")
    print("=" * 60)

    print("模型目录:", INT8_DIR)
    print("模型大小:", report["model_size_mb"], "MB")
    print("校准样本:", len(calibration_data))
    print("报告:", report_path)
    print(
        "总耗时:",
        round(time.perf_counter() - start_time, 2),
        "seconds",
    )

    del quantized_model
    del model
    gc.collect()


if __name__ == "__main__":
    main()
