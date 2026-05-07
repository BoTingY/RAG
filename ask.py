from __future__ import annotations

import argparse

from airplane_rag.generator import build_answer, build_evidence_packet, build_generation_prompt
from airplane_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="航空资料 RAG 命令行问答")
    parser.add_argument("question", help="用户问题")
    parser.add_argument("--index", default="storage/airplane_rag.pkl", help="索引路径")
    parser.add_argument("--top-k", type=int, default=8, help="返回证据数")
    parser.add_argument("--method", default="full", choices=["bm25", "dense", "hybrid", "hierarchical", "full"], help="实验方法名称，目前 full/hierarchical 使用完整检索链路")
    parser.add_argument("--reranker", default="heuristic", choices=["heuristic", "auto", "bge-reranker", "cross-encoder"], help="重排器")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-base", help="重排模型名称或本地路径")
    parser.add_argument("--device", default=None, help="模型设备，如 cuda 或 cpu")
    parser.add_argument("--show-evidence", action="store_true", help="输出证据包")
    parser.add_argument("--show-prompt", action="store_true", help="输出给 LLM 的证据组织 Prompt")
    args = parser.parse_args()

    retriever = HybridRetriever.load(
        args.index,
        reranker=args.reranker,
        reranker_model=args.reranker_model,
        device=args.device,
    )
    results = retriever.search(args.question, top_k=args.top_k)
    print(build_answer(args.question, results))
    if args.show_evidence:
        print("\n--- evidence packet ---")
        print(build_evidence_packet(args.question, results))
    if args.show_prompt:
        print("\n--- generation prompt ---")
        print(build_generation_prompt(args.question, results))


if __name__ == "__main__":
    main()
