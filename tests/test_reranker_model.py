
from FlagEmbedding import FlagReranker


def main():
    print("[1/3] 开始加载 BGE-Reranker-v2-m3")

    reranker = FlagReranker(
        "BAAI/bge-reranker-v2-m3",
        use_fp16=False,
        devices="cpu",
    )

    print("[2/3] 模型加载成功")

    pairs = [
        [
            "企业知识库问答系统是什么？",
            "企业知识库通过文档解析、向量检索和大语言模型实现智能问答。",
        ],
        [
            "企业知识库问答系统是什么？",
            "MySQL 是一种关系型数据库。",
        ],
    ]

    scores = reranker.compute_score(
        pairs,
        normalize=True,
    )

    print("[3/3] Reranker 测试成功")

    for index, score in enumerate(scores, start=1):
        print(f"测试样本 {index}，相关性分数：{score}")


if __name__ == "__main__":
    main()
