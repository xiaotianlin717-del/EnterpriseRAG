
from pathlib import Path
from typing import Sequence
import os

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class VectorStoreError(Exception):
    """向量数据库异常"""
    pass


class ChromaVectorStore:
    """ChromaDB 向量存储客户端"""

    DIMENSION = 1024

    def __init__(
        self,
        persist_directory=None,
        collection_name=None,
    ):
        self.persist_directory = Path(
            persist_directory
            or os.getenv(
                "CHROMA_PERSIST_DIR",
                str(PROJECT_ROOT / "data" / "chroma"),
            )
        )

        self.collection_name = (
            collection_name
            or os.getenv(
                "CHROMA_COLLECTION_NAME",
                "enterprise_documents",
            )
        )

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory)
            )

            self.collection = (
                self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            )

        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB 初始化失败：{exc}"
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence,
        embeddings: Sequence[Sequence[float]],
        user_id: int,
    ) -> int:
        """批量保存向量，并清理旧版本向量"""

        if len(chunks) != len(embeddings):
            raise ValueError("文本块与向量数量不一致")

        if not chunks:
            return 0

        document_ids = {
            int(chunk.document_id)
            for chunk in chunks
        }

        if len(document_ids) != 1:
            raise ValueError("一次只能处理一个文档")

        document_id = document_ids.pop()

        ids = []
        documents = []
        metadatas = []
        vectors = []

        for chunk, embedding in zip(chunks, embeddings):
            vector = list(embedding)

            if len(vector) != self.DIMENSION:
                raise ValueError(
                    f"向量维度错误：{len(vector)}"
                )

            ids.append(str(chunk.id))
            documents.append(chunk.content)

            metadatas.append({
                "document_id": document_id,
                "chunk_index": int(chunk.chunk_index),
                "user_id": int(user_id),
            })

            vectors.append(vector)

        try:
            # 查询旧向量
            old_result = self.collection.get(
                where={"document_id": document_id}
            )

            old_ids = set(old_result["ids"])
            new_ids = set(ids)

            # 写入新向量
            self.collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )

            # 清理已经失效的旧向量
            stale_ids = list(old_ids - new_ids)

            if stale_ids:
                self.collection.delete(ids=stale_ids)

            return len(ids)

        except Exception as exc:
            raise VectorStoreError(
                f"向量保存失败：{exc}"
            ) from exc

    def delete_document(self, document_id: int):
        """删除指定文档的全部向量"""

        try:
            self.collection.delete(
                where={
                    "document_id": int(document_id)
                }
            )

        except Exception as exc:
            raise VectorStoreError(
                f"删除文档向量失败：{exc}"
            ) from exc

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        user_id: int | None = None,
    ) -> list[dict]:
        """向量相似度检索"""

        if len(query_embedding) != self.DIMENSION:
            raise ValueError("查询向量必须为1024维")

        if top_k <= 0:
            raise ValueError("top_k 必须大于0")

        count = self.collection.count()

        if count == 0:
            return []

        where = (
            {"user_id": int(user_id)}
            if user_id is not None
            else None
        )

        try:
            results = self.collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=min(top_k, count),
                where=where,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

            output = []

            for i, chunk_id in enumerate(results["ids"][0]):
                output.append({
                    "chunk_id": chunk_id,
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })

            return output

        except Exception as exc:
            raise VectorStoreError(
                f"向量检索失败：{exc}"
            ) from exc

    def count(self) -> int:
        """获取向量总数"""
        return self.collection.count()
