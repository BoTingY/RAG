from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airplane_rag.evaluator import load_jsonl, write_csv
from airplane_rag.generator import build_answer
from airplane_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="生成质量结果导出")
    parser.add_argument("--index", default="storage/airplane_rag.pkl")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", default="results/generation_results.csv")
    args = parser.parse_args()

    retriever = HybridRetriever.load(args.index)
    rows = []
    for item in load_jsonl(args.questions):
        qid = str(item.get("id") or item.get("question_id"))
        question = str(item.get("question"))
        results = retriever.search(question, top_k=8)
        answer = build_answer(question, results)
        rows.append(
            {
                "question_id": qid,
                "question": question,
                "answer": answer,
                "completeness_score": "",
                "faithfulness_score": "",
                "clarity_score": "",
                "traceability_score": "",
                "comment": "",
            }
        )
    write_csv(args.output, rows)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
