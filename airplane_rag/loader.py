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

    if os.environ.get("AIRPLANE_RAG_DISABLE_OCR") != "1":
        ocr_text = read_pdf_with_rapidocr(path)
        if ocr_text.strip():
            return ocr_text

    if os.environ.get("AIRPLANE_RAG_ENABLE_TESSERACT_OCR") == "1":
        return read_pdf_with_tesseract(path, fitz)

    raise RuntimeError(
        f"{path.name} 未提取到文本层。该文件可能是扫描版/图片型 PDF；"
        "已尝试 OCR 但未获得有效文本。请确认 rapidocr-onnxruntime 已安装，"
        "或先用 OCR 软件转换为带文本层的 PDF。"
    )


def read_pdf_with_rapidocr(path: Path) -> str:
    try:
        import fitz  # type: ignore
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"{path.name} 是扫描版 PDF，需要 OCR。请先执行 pip install rapidocr-onnxruntime opencv-python==4.10.0.84。"
            f"原始错误：{exc}"
        ) from exc

    max_pages = int(os.environ.get("AIRPLANE_RAG_OCR_MAX_PAGES", "0") or "0")
    cache_path = ocr_cache_path(path, max_pages=max_pages)
    if cache_path.exists() and os.environ.get("AIRPLANE_RAG_FORCE_OCR") != "1":
        return cache_path.read_text(encoding="utf-8")

    dpi = int(os.environ.get("AIRPLANE_RAG_OCR_DPI", "144"))
    zoom = dpi / 72
    min_confidence = float(os.environ.get("AIRPLANE_RAG_OCR_MIN_CONF", "0.45"))

    ocr = RapidOCR()
    parts: list[str] = []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    start_page = 0
    if temp_path.exists() and os.environ.get("AIRPLANE_RAG_FORCE_OCR") != "1":
        partial_text = temp_path.read_text(encoding="utf-8")
        parts = [partial_text] if partial_text.strip() else []
        pages = re.findall(r"\[\[PAGE:(\d+)]]", partial_text)
        if pages:
            start_page = int(pages[-1])

    with fitz.open(str(path.resolve())) as pdf:
        total_pages = pdf.page_count if max_pages <= 0 else min(max_pages, pdf.page_count)
        for page_index in range(start_page, total_pages):
            page = pdf[page_index]
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            result, _ = ocr(image)
            lines = []
            for item in result or []:
                if len(item) >= 3 and float(item[2]) >= min_confidence:
                    lines.append(str(item[1]))
            text = "\n".join(lines).strip()
            if text:
                parts.append(f"\n[[PAGE:{page_index + 1}]]\n{text}")
            if (page_index + 1) % 10 == 0 or page_index + 1 == total_pages:
                temp_path.write_text("\n\n".join(parts), encoding="utf-8")
                print(f"OCR {path.name}: {page_index + 1}/{total_pages} pages")

    text = "\n\n".join(parts)
    if text.strip():
        temp_path.write_text(text, encoding="utf-8")
        temp_path.replace(cache_path)
    return text


def read_pdf_with_tesseract(path: Path, fitz_module: object) -> str:
    if not shutil.which("tesseract"):
        raise RuntimeError(
            f"{path.name} 是扫描版 PDF，未检测到 tesseract。请安装 Tesseract OCR 后重试。"
        )
    max_pages = int(os.environ.get("AIRPLANE_RAG_OCR_MAX_PAGES", "0") or "0")
    ocr_parts: list[str] = []
    with fitz_module.open(str(path.resolve())) as pdf:  # type: ignore[attr-defined]
        total_pages = pdf.page_count if max_pages <= 0 else min(max_pages, pdf.page_count)
        for page_index in range(total_pages):
            page = pdf[page_index]
            textpage = page.get_textpage_ocr(language=os.environ.get("AIRPLANE_RAG_OCR_LANG", "chi_sim+eng"))
            text = page.get_text("text", textpage=textpage).strip()
            if text:
                ocr_parts.append(f"\n[[PAGE:{page_index + 1}]]\n{text}")
    return "\n\n".join(ocr_parts)


def ocr_cache_path(path: Path, max_pages: int = 0) -> Path:
    stat = path.stat()
    key = stable_id(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}")
    suffix = f".pages{max_pages}" if max_pages > 0 else ""
    return Path("storage") / "ocr_cache" / f"{path.stem}.{key}{suffix}.txt"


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
