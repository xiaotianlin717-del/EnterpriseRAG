from io import BytesIO

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from backend.app.services.document_parser import (
    DocumentParser,
    DocumentParseError,
)


def _build_text_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=144)

    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)

    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_ref,
        }),
    })

    stream = DecodedStreamObject()
    stream.set_data(
        f"BT /F1 12 Tf 10 72 Td ({text}) Tj ET".encode("ascii")
    )
    page[NameObject("/Contents")] = writer._add_object(stream)

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_parse_txt(tmp_path):
    file_path = tmp_path / "test.txt"
    file_path.write_text(
        "EnterpriseRAG\n智能知识库",
        encoding="utf-8",
    )

    text = DocumentParser.parse(file_path)

    assert "EnterpriseRAG" in text
    assert "智能知识库" in text


def test_parse_docx(tmp_path):
    file_path = tmp_path / "test.docx"

    doc = Document()
    doc.add_paragraph("EnterpriseRAG")
    doc.add_paragraph("智能知识库")
    doc.save(file_path)

    text = DocumentParser.parse(file_path)

    assert "EnterpriseRAG" in text
    assert "智能知识库" in text


def test_parse_pdf(tmp_path):
    file_path = tmp_path / "test.pdf"
    file_path.write_bytes(_build_text_pdf("EnterpriseRAG"))

    text = DocumentParser.parse(file_path)

    assert "EnterpriseRAG" in text


def test_parse_invalid_pdf(tmp_path):
    file_path = tmp_path / "broken.pdf"
    file_path.write_bytes(b"not a real pdf")

    with pytest.raises(DocumentParseError):
        DocumentParser.parse(file_path)


def test_parse_encrypted_pdf(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=144, height=144)
    writer.encrypt("secret-pass")

    file_path = tmp_path / "encrypted.pdf"
    with file_path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(DocumentParseError):
        DocumentParser.parse(file_path)


def test_unsupported_file(tmp_path):
    file_path = tmp_path / "test.xlsx"
    file_path.write_text("test", encoding="utf-8")

    with pytest.raises(DocumentParseError):
        DocumentParser.parse(file_path)


def test_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(DocumentParseError):
        DocumentParser.parse(file_path)


def test_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(DocumentParseError):
        DocumentParser.parse(file_path)
