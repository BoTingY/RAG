from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_annotations(path: str | Path) -> dict[str, dict[str, set[str]]]:
    data: dict[str, dict[str, set[str]]] = {}
    for item in load_jsonl(path):
        qid = str(item.get("question_id") or item.get("id"))
        core = set(map(str, item.get("core_chunks") or item.get("core") or []))
        extended = set(map(str, item.get("extended_chunks") or item.get("extended") or []))
        relevant = set(map(str, item.get("relevant_chunks") or item.get("relevant") or []))
        data[qid] = {
            "core": core,
            "extended": extended,
            "relevant": relevant | core | extended,
        }
    return data


def retrieval_metrics(predicted: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = predicted[:k]
    if not relevant:
        return {f"recall@{k}": 0.0, f"precision@{k}": 0.0, "mrr": 0.0, f"ndcg@{k}": 0.0}
    hits = [1 if chunk_id in relevant else 0 for chunk_id in top]
    recall = sum(hits) / len(relevant)
    precision = sum(hits) / max(len(top), 1)
    mrr = 0.0
    for idx, hit in enumerate(hits, start=1):
        if hit:
            mrr = 1.0 / idx
            break
    dcg = sum(hit / math.log2(idx + 2) for idx, hit in enumerate(hits))
    ideal_hits = [1] * min(len(relevant), k)
    idcg = sum(hit / math.log2(idx + 2) for idx, hit in enumerate(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0
    return {f"recall@{k}": recall, f"precision@{k}": precision, "mrr": mrr, f"ndcg@{k}": ndcg}


def average_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

