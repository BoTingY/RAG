from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from airplane_rag.generator import build_answer, build_evidence_packet, build_generation_prompt
from airplane_rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
INDEX_PATH = ROOT / "storage" / "airplane_rag.pkl"
CHUNKS_PATH = ROOT / "storage" / "chunks.jsonl"
FRONTEND_DIR = ROOT / "frontend"

INDEX_LOCK = threading.Lock()
BUILD_LOCK = threading.Lock()
RETRIEVER: HybridRetriever | None = None
RETRIEVER_MTIME: float | None = None
BUILD_STATE: dict[str, Any] = {
    "running": False,
    "message": "",
    "error": "",
    "started_at": None,
    "finished_at": None,
}


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "AirplaneRAG/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            self.write_json(status_payload())
            return
        if parsed.path == "/api/files":
            self.write_json({"files": list_documents()})
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/build":
            payload = self.read_json()
            self.handle_build(payload)
            return
        if parsed.path == "/api/ask":
            payload = self.read_json()
            self.handle_ask(payload)
            return
        self.write_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def handle_build(self, payload: dict[str, Any]) -> None:
        if BUILD_LOCK.locked():
            self.write_json({"ok": False, "error": "知识库正在构建中"}, HTTPStatus.CONFLICT)
            return

        docs_dir = Path(payload.get("docs_dir") or DOCS_DIR)
        if not docs_dir.is_absolute():
            docs_dir = ROOT / docs_dir
        chunk_size = int(payload.get("chunk_size") or 680)
        overlap = int(payload.get("overlap") or 100)
        ocr_max_pages = payload.get("ocr_max_pages")
        embedding = payload.get("embedding") or "auto"
        vector_index = payload.get("vector_index") or "auto"

        thread = threading.Thread(
            target=build_index_job,
            args=(docs_dir, chunk_size, overlap, ocr_max_pages, embedding, vector_index),
            daemon=True,
        )
        thread.start()
        self.write_json({"ok": True, "state": BUILD_STATE})

    def handle_ask(self, payload: dict[str, Any]) -> None:
        question = str(payload.get("question") or "").strip()
        top_k = int(payload.get("top_k") or 8)
        if not question:
            self.write_json({"error": "问题不能为空"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            retriever = get_retriever()
            results = retriever.search(question, top_k=top_k)
            packet = build_evidence_packet(question, results)
            self.write_json(
                {
                    "question": question,
                    "answer": build_answer(question, results),
                    "evidence_packet": packet,
                    "generation_prompt": build_generation_prompt(question, results),
                    "trace": retriever.last_trace,
                    "results": [
                        {
                            "chunk_id": r.chunk.id,
                            "document": r.chunk.document_title,
                            "section": r.chunk.section_title,
                            "page": r.chunk.page,
                            "path": r.chunk.path,
                            "relation": r.relation,
                            "reason": r.reason,
                            "sparse_score": r.sparse_score,
                            "dense_score": r.dense_score,
                            "hierarchy_score": r.hierarchy_score,
                            "rerank_score": r.rerank_score,
                            "text": r.chunk.text,
                        }
                        for r in results
                    ],
                }
            )
        except Exception as exc:
            self.write_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def serve_static(self, route_path: str) -> None:
        route_path = unquote(route_path)
        if route_path in {"", "/"}:
            file_path = FRONTEND_DIR / "index.html"
        else:
            safe_parts = [part for part in route_path.strip("/").split("/") if part not in {"", ".", ".."}]
            file_path = FRONTEND_DIR.joinpath(*safe_parts)

        try:
            resolved = file_path.resolve()
            if not str(resolved).startswith(str(FRONTEND_DIR.resolve())) or not resolved.is_file():
                self.write_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
            data = resolved.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError as exc:
            self.write_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def write_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def build_index_job(
    docs_dir: Path,
    chunk_size: int,
    overlap: int,
    ocr_max_pages: Any,
    embedding: str,
    vector_index: str,
) -> None:
    global RETRIEVER, RETRIEVER_MTIME
    with BUILD_LOCK:
        BUILD_STATE.update(
            {
                "running": True,
                "message": "正在解析资料并构建索引",
                "error": "",
                "started_at": time.time(),
                "finished_at": None,
            }
        )
        old_ocr_max_pages = os.environ.get("AIRPLANE_RAG_OCR_MAX_PAGES")
        try:
            if ocr_max_pages not in {None, "", 0, "0"}:
                os.environ["AIRPLANE_RAG_OCR_MAX_PAGES"] = str(ocr_max_pages)
            elif "AIRPLANE_RAG_OCR_MAX_PAGES" in os.environ:
                os.environ.pop("AIRPLANE_RAG_OCR_MAX_PAGES")

            retriever = HybridRetriever.build(
                docs_dir,
                chunk_size=chunk_size,
                overlap=overlap,
                embedding=embedding,
                vector_index=vector_index,
            )
            retriever.save(INDEX_PATH)
            export_chunks(retriever, CHUNKS_PATH)
            with INDEX_LOCK:
                RETRIEVER = retriever
                RETRIEVER_MTIME = INDEX_PATH.stat().st_mtime
            BUILD_STATE.update(
                {
                    "message": f"构建完成：{len(retriever.index.documents)} 个文档，{len(retriever.index.sections)} 个章节，{len(retriever.index.chunks)} 个知识单元；embedding={retriever.index.embedding_backend_name}, index={retriever.index.vector_index_type}",
                    "error": "",
                }
            )
        except Exception as exc:
            BUILD_STATE.update({"message": "构建失败", "error": str(exc)})
        finally:
            if old_ocr_max_pages is None:
                os.environ.pop("AIRPLANE_RAG_OCR_MAX_PAGES", None)
            else:
                os.environ["AIRPLANE_RAG_OCR_MAX_PAGES"] = old_ocr_max_pages
            BUILD_STATE.update({"running": False, "finished_at": time.time()})


def export_chunks(retriever: HybridRetriever, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in retriever.index.chunks:
            item = {
                "chunk_id": chunk.id,
                "doc_id": chunk.document_id,
                "doc_name": chunk.document_title,
                "section_id": chunk.section_id,
                "section": chunk.section_title,
                "level": chunk.level,
                "page": chunk.page,
                "content": chunk.text,
                "path": chunk.path,
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def get_retriever() -> HybridRetriever:
    global RETRIEVER, RETRIEVER_MTIME
    if not INDEX_PATH.exists():
        raise RuntimeError("知识库索引不存在，请先构建索引。")
    mtime = INDEX_PATH.stat().st_mtime
    with INDEX_LOCK:
        if RETRIEVER is None or RETRIEVER_MTIME != mtime:
            RETRIEVER = HybridRetriever.load(INDEX_PATH)
            RETRIEVER_MTIME = mtime
        return RETRIEVER


def status_payload() -> dict[str, Any]:
    chunk_count = 0
    if CHUNKS_PATH.exists():
        with CHUNKS_PATH.open("r", encoding="utf-8") as f:
            chunk_count = sum(1 for _ in f)
    return {
        "index_exists": INDEX_PATH.exists(),
        "index_path": str(INDEX_PATH),
        "chunks_path": str(CHUNKS_PATH),
        "chunk_count": chunk_count,
        "documents": list_documents(),
        "build": BUILD_STATE,
    }


def list_documents() -> list[dict[str, Any]]:
    if not DOCS_DIR.exists():
        return []
    files = []
    for path in sorted(DOCS_DIR.iterdir()):
        if path.is_file() and path.name != ".gitkeep":
            files.append(
                {
                    "name": path.name,
                    "size": path.stat().st_size,
                    "modified": path.stat().st_mtime,
                    "extension": path.suffix.lower(),
                }
            )
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Airplane RAG API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="启动后打开浏览器")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ApiHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Airplane RAG 前后端服务已启动：{url}")
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
