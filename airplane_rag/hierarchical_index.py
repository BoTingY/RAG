from __future__ import annotations

from dataclasses import dataclass

from .bm25_index import BM25Index
from .chunker import chunk_sections, parse_sections
from .embedding import create_embedding_backend
from .faiss_index import DenseIndex
from .loader import load_documents
from .models import Chunk, Document, Section


@dataclass
class HierarchicalRagIndex:
    documents: list[Document]
    sections: list[Section]
    chunks: list[Chunk]
    doc_bm25: BM25Index
    section_bm25: BM25Index
    chunk_bm25: BM25Index
    doc_dense: DenseIndex
    section_dense: DenseIndex
    chunk_dense: DenseIndex
    embedding_backend_name: str
    vector_index_type: str

    @classmethod
    def build(
        cls,
        docs_dir: str,
        chunk_size: int = 680,
        overlap: int = 100,
        embedding: str = "auto",
        vector_index: str = "auto",
        embedding_model: str = "BAAI/bge-m3",
        device: str | None = None,
    ) -> "HierarchicalRagIndex":
        documents = load_documents(docs_dir)
        sections = [section for doc in documents for section in parse_sections(doc)]
        chunks = chunk_sections(documents, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(f"没有在 {docs_dir} 发现可索引文档，请放入 pdf/txt/md/doc/docx 资料。")

        doc_texts = [f"{doc.title}\n{doc.text}" for doc in documents]
        section_texts = [f"{section.title}\n{section.text}" for section in sections]
        chunk_texts = [f"{chunk.document_title}\n{chunk.section_title}\n{chunk.text}" for chunk in chunks]

        doc_backend = create_embedding_backend(embedding, model_name=embedding_model, device=device)
        section_backend = create_embedding_backend(embedding, model_name=embedding_model, device=device)
        chunk_backend = create_embedding_backend(embedding, model_name=embedding_model, device=device)

        doc_dense = DenseIndex.build(doc_texts, doc_backend, vector_index)
        section_dense = DenseIndex.build(section_texts, section_backend, vector_index)
        chunk_dense = DenseIndex.build(chunk_texts, chunk_backend, vector_index)

        return cls(
            documents=documents,
            sections=sections,
            chunks=chunks,
            doc_bm25=BM25Index.build(doc_texts),
            section_bm25=BM25Index.build(section_texts),
            chunk_bm25=BM25Index.build(chunk_texts),
            doc_dense=doc_dense,
            section_dense=section_dense,
            chunk_dense=chunk_dense,
            embedding_backend_name=chunk_dense.backend.name,
            vector_index_type=chunk_dense.index_type,
        )

