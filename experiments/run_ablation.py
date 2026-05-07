from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_retrieval_eval import run_method
from airplane_rag.evaluator import average_rows, load_annotations, load_jsonl, retrieval_metrics, write_csv
from airplane_rag.retriever import HybridRetriever


ABLATIONS = {
    "Full Method": "full",
    "w/o Hierarchy": "hybrid",
    "w/o BM25": "dense",
    "w/o Dense": "bm25",
    "w/o Reranker": "hierarchical",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="消融实验")
    parser.add_argument("--index", default="storage/airplane_rag.pkl")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="results/ablation_results.csv")
    args = parser.parse_args()

    retriever = HybridRetriever.load(args.index)
    questions = load_jsonl(args.questions)
    annotations = load_annotations(args.annotations)
    rows = []
    for label, method in ABLATIONS.items():
        metric_rows = []
        for item in questions:
            qid = str(item.get("id") or item.get("question_id"))
            predicted = run_method(retriever, str(item.get("question")), method, args.k)
            relevant = annotations.get(qid, {}).get("relevant", set())
            metrics = retrieval_metrics(predicted, relevant, args.k)
            metric_rows.append(metrics)
        rows.append({"method": label, **average_rows(metric_rows)})
    write_csv(args.output, rows)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
