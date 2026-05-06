from __future__ import annotations

from pathlib import Path

import streamlit as st

from airplane_rag.generator import build_answer
from airplane_rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
INDEX_PATH = ROOT / "storage" / "airplane_rag.pkl"


st.set_page_config(page_title="航空飞机资料智能问答系统", page_icon="airplane", layout="wide")

st.title("航空飞机资料智能问答系统")

with st.sidebar:
    st.header("知识库")
    docs_dir = st.text_input("资料目录", str(DOCS_DIR))
    chunk_size = st.slider("知识单元长度", 300, 1000, 680, 20)
    overlap = st.slider("重叠长度", 30, 240, 100, 10)
    top_k = st.slider("返回证据数", 3, 15, 8, 1)
    rebuild = st.button("构建/重建索引", type="primary")

    st.divider()
    st.caption("支持 PDF/TXT/Markdown；Windows + Word 环境下支持 doc/docx。")


@st.cache_resource(show_spinner=False)
def load_index(index_path: str, mtime: float) -> HybridRetriever:
    return HybridRetriever.load(index_path)


if rebuild:
    try:
        with st.spinner("正在解析文档、切分知识单元并构建混合索引..."):
            retriever = HybridRetriever.build(docs_dir, chunk_size=chunk_size, overlap=overlap)
            retriever.save(INDEX_PATH)
            load_index.clear()
        st.success(f"索引构建完成：{len(retriever.index.chunks)} 个知识单元")
    except Exception as exc:
        st.error(str(exc))

query = st.chat_input("请输入航空飞机资料问题")

if not INDEX_PATH.exists():
    st.info("请先将 PDF/TXT/Markdown/Word 航空资料放入 data/docs/，然后在左侧构建索引。")
else:
    mtime = INDEX_PATH.stat().st_mtime
    retriever = load_index(str(INDEX_PATH), mtime)
    st.caption(f"当前索引包含 {len(retriever.index.chunks)} 个知识单元")

    if query:
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            with st.spinner("正在执行分层混合检索、关联辨识与证据组织..."):
                results = retriever.search(query, top_k=top_k)
                answer = build_answer(query, results)
            st.markdown(answer)

            st.subheader("检索与重排明细")
            for i, r in enumerate(results, start=1):
                with st.expander(
                    f"{i}. [{r.relation}] {r.chunk.document_title} / {r.chunk.section_title} "
                    f"score={r.rerank_score:.3f}"
                ):
                    st.write(r.chunk.text)
                    st.json(
                        {
                            "sparse_bm25": round(r.sparse_score, 4),
                            "dense_tfidf": round(r.dense_score, 4),
                            "hierarchy": round(r.hierarchy_score, 4),
                            "rerank": round(r.rerank_score, 4),
                            "reason": r.reason,
                            "source": r.chunk.path,
                        }
                    )
