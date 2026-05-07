from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airplane_rag.evaluator import load_annotations, load_jsonl, write_csv
from airplane_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="重排与证据分类评估")
    parser.add_argument("--index", default="storage/airplane_rag.pkl")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="results/rerank_results.csv")
    args = parser.parse_args()

    retriever = HybridRetriever.load(args.index)
    questions = load_jsonl(args.questions)
    annotations = load_annotations(args.annotations)
    rows = []
    for item in questions:
        qid = str(item.get("id") or item.get("question_id"))
        question = str(item.get("question"))
        results = retriever.search(question, top_k=10, candidate_k=30)
        ann = annotations.get(qid, {})
        core = ann.get("core", set())
        extended = ann.get("extended", set())
        predicted = [result.chunk.id for result in results]
        rows.append(
            {
                "question_id": qid,
                "core_coverage": coverage(predicted, core),
                "extended_coverage": coverage(predicted, extended),
                "noise_ratio": sum(1 for result in results if result.relation == "noise") / max(len(results), 1),
                "core_predicted": sum(1 for result in results if result.relation == "core"),
                "extended_predicted": sum(1 for result in results if result.relation == "extended"),
            }
        )
    write_csv(args.output, rows)
    print(f"saved={args.output}")


def coverage(predicted: list[str], gold: set[str]) -> float:
    if not gold:
        return 0.0
    return len(set(predicted) & gold) / len(gold)


if __name__ == "__main__":
    main()
