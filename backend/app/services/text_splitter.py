
class RecursiveCharacterTextSplitter:
    """递归字符文本切分器"""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: list[str] | None = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap 必须大于等于 0 且小于 chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.separators = separators or [
    "\n\n",
    "\n",
    "。",
    ".",
    "！",
    "？",
    "!",
    "?",
    "；",
    ";",
    "，",
    ",",
    " ",
]

    def split_text(self, text: str) -> list[str]:
        """将文本切分为多个带重叠的文本块"""

        text = text.strip()

        if not text:
            return []

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(
                start + self.chunk_size,
                text_length,
            )

            if end < text_length:
                window = text[start:end]

                min_boundary = max(
                    self.chunk_overlap + 1,
                    self.chunk_size // 2,
                )

                # 优先寻找段落、换行和句子边界
                for separator in self.separators:
                    position = window.rfind(separator)

                    if position >= min_boundary:
                        end = start + position + len(separator)
                        break

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            # 保留上一块末尾的一部分内容
            start = max(
                start + 1,
                end - self.chunk_overlap,
            )

        return chunks
