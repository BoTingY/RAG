from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

from .models import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".doc", ".docx"}


def stable_id(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()[:12]


def clean_text(text: str) -> str:
    text = text.replace("\u3000", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(root: str | Path) -> list[Document]:
    root = Path(root)
    docs: list[Document] = []
    failures: list[str] = []
    if not root.exists():
        return docs
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                text = read_document(path)
            except RuntimeError as exc:
                failures.append(str(exc))
                continue
            if text.strip():
                docs.append(
                    Document(
                        id=stable_id(str(path.resolve())),
                        title=path.stem,
                        path=str(path.resolve()),
                        text=clean_text(text),
                        metadata={"extension": path.suffix.lower()},
                    )
                )
            else:
                failures.append(f"{path.name} 未提取到有效文本。")
    if not docs and failures:
        detail = "\n".join(f"- {item}" for item in failures[:8])
        raise RuntimeError(f"没有成功解析出可索引文档，详情：\n{detail}")
    return docs


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return read_text_file(path)
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in {".doc", ".docx"}:
        return read_word_with_com(path)
    return ""


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="ignore")


def read_pdf(path: Path) -> str:
    try:
        import fitz  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"读取 {path.name} 需要安装 PyMuPDF：pip install pymupdf。原始错误：{exc}"
        ) from exc

    parts: list[str] = []
    with fitz.open(str(path.resolve())) as pdf:
        for idx, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                parts.append(f"\n[[PAGE:{idx}]]\n{text}")
        if parts:
            return "\n\n".join(parts)

        if os.environ.get("AIRPLANE_RAG_ENABLE_OCR") == "1":
            if not shutil.which("tesseract"):
                raise RuntimeError(
                    f"{path.name} 是扫描版 PDF，未检测到 tesseract。请安装 Tesseract OCR 后重试，"
                    "或先用 OCR 软件转换为带文本层的 PDF。"
                )
            max_pages = int(os.environ.get("AIRPLANE_RAG_OCR_MAX_PAGES", "0") or "0")
            ocr_parts: list[str] = []
            pages = pdf if max_pages <= 0 else [pdf[i] for i in range(min(max_pages, pdf.page_count))]
            for idx, page in enumerate(pages, start=1):
                textpage = page.get_textpage_ocr(language=os.environ.get("AIRPLANE_RAG_OCR_LANG", "chi_sim+eng"))
                text = page.get_text("text", textpage=textpage).strip()
                if text:
                    ocr_parts.append(f"\n[[PAGE:{idx}]]\n{text}")
            if ocr_parts:
                return "\n\n".join(ocr_parts)

    raise RuntimeError(
        f"{path.name} 未提取到文本层。该文件可能是扫描版/图片型 PDF；"
        "请先进行 OCR，或安装 Tesseract 后设置 AIRPLANE_RAG_ENABLE_OCR=1 再构建索引。"
    )


def read_word_with_com(path: Path) -> str:
    try:
        import win32com.client  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"读取 {path.name} 需要安装 Microsoft Word 或先转为 txt/md。原始错误：{exc}"
        ) from exc

    word = None
    temp_path = path.with_suffix(path.suffix + ".rag.tmp.txt")
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(str(path.resolve()), False, True)
        doc.SaveAs(str(temp_path.resolve()), FileFormat=2)
        doc.Close(False)
        return read_text_file(temp_path)
    finally:
        try:
            if word is not None:
                word.Quit()
        except Exception:
            pass
        try:
            if temp_path.exists():
                os.remove(temp_path)
        except OSError:
            pass
