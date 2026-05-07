from __future__ import annotations

import argparse
import json
from pathlib import Path

from airplane_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="构建航空资料 RAG 知识库")
    parser.add_argument("--docs", default="data/docs", help="航空资料目录")
    parser.add_argument("--index-path", "--output-index", default="storage/airplane_rag.pkl", help="索引输出路径")
    parser.add_argument("--chunks", default="storage/chunks.jsonl", help="知识单元 JSONL 输出路径")
    parser.add_argument("--chunk-size", type=int, default=680, help="知识单元长度")
    parser.add_argument("--overlap", type=int, default=100, help="重叠长度")
    parser.add_argument("--embedding", default="auto", choices=["auto", "bge-m3", "tfidf"], help="稠密检索 embedding 后端")
    parser.add_argument("--index", dest="vector_index", default="auto", choices=["auto", "faiss", "numpy"], help="向量索引类型")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3", help="BGE embedding 模型名称或本地路径")
    parser.add_argument("--reranker", default="heuristic", choices=["heuristic", "auto", "bge-reranker", "cross-encoder"], help="构建后用于验证的重排器")
    parser.add_argument("--device", default=None, help="模型设备，如 cuda 或 cpu")
    args = parser.parse_args()

    retriever = HybridRetriever.build(
        args.docs,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding=args.embedding,
        vector_index=args.vector_index,
        embedding_model=args.embedding_model,
        reranker=args.reranker,
        device=args.device,
    )
    retriever.save(args.index_path)
    export_chunks(retriever, args.chunks)
    print(f"documents={len(retriever.index.documents)}")
    print(f"sections={len(retriever.index.sections)}")
    print(f"chunks={len(retriever.index.chunks)}")
    print(f"embedding={retriever.index.embedding_backend_name}")
    print(f"vector_index={retriever.index.vector_index_type}")
    print(f"index={Path(args.index_path).resolve()}")
    print(f"chunks_jsonl={Path(args.chunks).resolve()}")


def export_chunks(retriever: HybridRetriever, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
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


if __name__ == "__main__":
    main()
