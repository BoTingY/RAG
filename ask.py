from __future__ import annotations

import argparse

from airplane_rag.generator import build_answer, build_evidence_packet, build_generation_prompt
from airplane_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="航空资料 RAG 命令行问答")
    parser.add_argument("question", help="用户问题")
    parser.add_argument("--index", default="storage/airplane_rag.pkl", help="索引路径")
    parser.add_argument("--top-k", type=int, default=8, help="返回证据数")
    parser.add_argument("--show-prompt", action="store_true", help="输出给 LLM 的证据组织 Prompt")
    args = parser.parse_args()

    retriever = HybridRetriever.load(args.index)
    results = retriever.search(args.question, top_k=args.top_k)
    print(build_answer(args.question, results))
    print("\n--- evidence packet ---")
    print(build_evidence_packet(args.question, results))
    if args.show_prompt:
        print("\n--- generation prompt ---")
        print(build_generation_prompt(args.question, results))


if __name__ == "__main__":
    main()

