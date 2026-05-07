from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airplane_rag.evaluator import average_rows, load_annotations, load_jsonl, retrieval_metrics, write_csv
from airplane_rag.retriever import HybridRetriever, normalize


def main() -> None:
    parser = argparse.ArgumentParser(description="检索效果评估")
    parser.add_argument("--index", default="storage/airplane_rag.pkl")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid", "hierarchical", "full"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="results/retrieval_results.csv")
    args = parser.parse_args()

    retriever = HybridRetriever.load(args.index)
    questions = load_jsonl(args.questions)
    annotations = load_annotations(args.annotations)

    rows = []
    for method in args.methods:
        metric_rows = []
        for item in questions:
            qid = str(item.get("id") or item.get("question_id"))
            question = str(item.get("question"))
            predicted = run_method(retriever, question, method, args.k)
            relevant = annotations.get(qid, {}).get("relevant", set())
            metrics = retrieval_metrics(predicted, relevant, args.k)
            metric_rows.append(metrics)
            rows.append({"method": method, "question_id": qid, **metrics})
        avg = average_rows(metric_rows)
        rows.append({"method": method, "question_id": "AVG", **avg})

    write_csv(args.output, rows)
    print(f"saved={args.output}")


def run_method(retriever: HybridRetriever, question: str, method: str, k: int) -> list[str]:
    if method == "bm25":
        hits = retriever.index.chunk_bm25.search(question, k)
        return [retriever.index.chunks[idx].id for _, idx in hits]
    if method == "dense":
        hits = retriever.index.chunk_dense.search(question, k)
        return [retriever.index.chunks[idx].id for _, idx in hits]
    if method == "hybrid":
        sparse = normalize(retriever.index.chunk_bm25.score(question))
        dense = normalize(retriever.index.chunk_dense.score(question))
        hits = sorted(
            [(0.35 * sparse[idx] + 0.45 * dense[idx], idx) for idx in range(len(retriever.index.chunks))],
            reverse=True,
        )[:k]
        return [retriever.index.chunks[idx].id for _, idx in hits]
    results = retriever.search(question, top_k=k, candidate_k=max(30, k))
    return [result.chunk.id for result in results]


if __name__ == "__main__":
    main()
