from pathlib import Path

from docx import Document
from pypdf import PdfReader


class DocumentParseError(Exception):
    """文档解析异常"""
    pass


class DocumentParser:
    """支持 PDF、DOCX、TXT 文档解析"""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

    @classmethod
    def parse(cls, file_path: str | Path) -> str:
        """根据文件类型解析文档"""

        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise DocumentParseError(
                f"文件不存在：{path}"
            )

        extension = path.suffix.lower()

        if extension not in cls.SUPPORTED_EXTENSIONS:
            raise DocumentParseError(
                f"暂不支持的文件类型：{extension}"
            )

        try:
            if extension == ".pdf":
                text = cls._parse_pdf(path)

            elif extension == ".docx":
                text = cls._parse_docx(path)

            else:
                text = cls._parse_txt(path)

            text = cls._clean_text(text)

            if not text:
                raise DocumentParseError(
                    "文档内容为空，请检查文件内容"
                )

            return text

        except DocumentParseError:
            raise

        except Exception as exc:
            raise DocumentParseError(
                f"文档解析失败：{exc}"
            ) from exc

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        """解析 PDF（使用 BSD-3-Clause 许可的 pypdf）"""

        reader = PdfReader(str(path))

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise DocumentParseError(
                    "PDF 已加密，无法解析"
                ) from exc

            if not decrypted:
                raise DocumentParseError(
                    "PDF 已加密，无法解析"
                )

        pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        return "\n".join(pages)

    @staticmethod
    def _parse_docx(path: Path) -> str:
        """解析 Word 文档"""

        doc = Document(str(path))

        contents = []

        # 提取段落
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                contents.append(paragraph.text)

        # 提取表格
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                )
                if row_text.strip():
                    contents.append(row_text)

        return "\n".join(contents)

    @staticmethod
    def _parse_txt(path: Path) -> str:
        """解析 TXT，兼容常见中文编码"""

        raw = path.read_bytes()

        for encoding in (
            "utf-8-sig",
            "utf-8",
            "gb18030",
            "utf-16",
        ):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue

        raise DocumentParseError(
            "TXT 文件编码无法识别"
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        """基础文本清洗"""

        text = text.replace("\x00", "")
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        lines = [
            line.strip()
            for line in text.split("\n")
        ]

        return "\n".join(
            line for line in lines if line
        )
