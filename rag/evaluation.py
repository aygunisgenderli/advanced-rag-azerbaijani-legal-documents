"""Small bilingual retrieval benchmark; no paid LLM calls required."""
import json
import math
import re
from pathlib import Path
from statistics import mean
from time import perf_counter
from .retrieval import rerank

QUESTIONS = Path(__file__).resolve().parents[1] / "data/evaluation_questions.json"
CLAUSE_RE = re.compile(r"(?<![\w.])(?:\d+\.){2,5}(?=\s)")


def load_questions():
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


def relevant_ids(example, sections, chunks):
    # Hand-labeled clause IDs mapped to chunk spans, rather than unstable chunk IDs.
    labels = example["clauses"]
    spans = []
    for label in labels:
        section = next(s for s in sections if s.number == int(label.split(".")[0]))
        matches = list(CLAUSE_RE.finditer(section.text))
        indices = [i for i, m in enumerate(matches) if m.group() == label]
        if len(indices) != 1:
            raise ValueError(f"Unresolved gold clause {label}")
        i = indices[0]
        start = matches[i].start()
        end = matches[i+1].start() if i+1 < len(matches) else len(section.text)
        spans.append((section.number, start, end))
    if not labels:
        relevant = {c.id for c in chunks if c.section == example["section"]}
    else:
        relevant = {
            c.id for c in chunks for section, a, b in spans
            if c.section == section
            and max(0, min(c.end, b) - max(c.start, a)) >= min(80, (b-a)/2)
        }
    if not relevant:
        raise ValueError(f"No chunk label for {example['id']}")
    return relevant


def metrics(ranked_ids, relevant, k):
    if not relevant or k < 1:
        raise ValueError("Metrics require nonempty gold labels and k >= 1.")
    ranked = ranked_ids[:k]
    if len(set(ranked)) != len(ranked):
        raise ValueError("Rankings must not contain duplicate IDs.")
    flags = [int(i in relevant) for i in ranked]
    hits = sum(flags)
    dcg = sum(v / math.log2(i+2) for i, v in enumerate(flags))
    idcg = sum(1 / math.log2(i+2) for i in range(min(k, len(relevant))))
    return {"hit": float(hits > 0), "precision": hits/k, "recall": hits/len(relevant),
            "mrr": next((1/(i+1) for i, v in enumerate(flags) if v), 0.0),
            "ndcg": dcg/idcg}


def evaluate(retriever, cross_encoder, sections, questions=None, initial_k=10, final_k=3):
    if not 1 <= final_k <= initial_k <= len(retriever.chunks):
        raise ValueError("Require 1 <= final_k <= initial_k <= corpus size.")
    questions = load_questions() if questions is None else questions
    if not questions:
        raise ValueError("Evaluation question list is empty.")
    rows = []
    for item in questions:
        gold = relevant_ids(item, sections, retriever.chunks)
        t0 = perf_counter()
        initial = retriever.search(item["question"], initial_k)
        t1 = perf_counter()
        final = rerank(item["question"], initial, cross_encoder, final_k)
        t2 = perf_counter()
        before = [c.chunk.id for c in initial]
        after = [c.chunk.id for c in final]
        rows.append({"id": item["id"], "question": item["question"], "gold": sorted(gold),
                     "initial_ids": before, "reranked_ids": after,
                     "initial_at_k": metrics(before, gold, initial_k),
                     "baseline_at_final_k": metrics(before, gold, final_k),
                     "reranked_at_final_k": metrics(after, gold, final_k),
                     "retrieval_ms": (t1-t0)*1000, "reranking_ms": (t2-t1)*1000})
    summary = {
        stage: {name: mean(row[stage][name] for row in rows) for name in rows[0][stage]}
        for stage in ("initial_at_k", "baseline_at_final_k", "reranked_at_final_k")
    }
    summary["mean_retrieval_ms"] = mean(row["retrieval_ms"] for row in rows)
    summary["mean_reranking_ms"] = mean(row["reranking_ms"] for row in rows)
    return {"initial_k": initial_k, "final_k": final_k, "questions": len(rows),
            "summary": summary, "per_question": rows}
