"""Run many questions through one config and get a first quality snapshot.

Ground-truth checks per question (seeds of the Phase 3 metrics):
  gold_hit       - was the gold passage among the retrieved chunks?    (retrieval)
  gold_rank      - at which rank did it appear (None if missing)?      (retrieval)
  answer_in_ctx  - does any gold answer string appear in the context?  (sufficiency)

Usage:  python -m scripts.run_batch --limit 50 --llm_provider none --run_name retrieval_only
        python -m scripts.run_batch --limit 50 --run_name baseline
"""
import argparse

from raginsight.config import add_config_args, config_from_args
from raginsight.io_utils import read_jsonl
from raginsight.pipeline import RAGPipeline


def gold_checks(retrieved: list[dict], gold_doc_id: str, answers: list[str]) -> dict:
    context = " ".join(c["text"] for c in retrieved).lower()
    gold_rank = next((c["rank"] for c in retrieved if c["doc_id"] == gold_doc_id), None)
    return {
        "gold_hit": gold_rank is not None,
        "gold_rank": gold_rank,
        "answer_in_ctx": any(a.lower() in context for a in answers),
    }


def summarise(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0, "recall_at_k": 0.0, "mrr": 0.0, "answer_in_ctx": 0.0, "avg_generate_ms": 0.0}
    return {
        "n": n,
        "recall_at_k": sum(r["gold_hit"] for r in results) / n,
        "mrr": sum(1 / r["gold_rank"] for r in results if r["gold_rank"]) / n,
        "answer_in_ctx": sum(r["answer_in_ctx"] for r in results) / n,
        "avg_generate_ms": sum(r["generate_ms"] for r in results) / n,
    }


def main():
    p = add_config_args(argparse.ArgumentParser())
    p.add_argument("--questions", default="data/questions.jsonl")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--run_name", default="baseline")
    args = p.parse_args()

    cfg = config_from_args(args)
    pipe = RAGPipeline(cfg)
    qs = read_jsonl(args.questions)[: args.limit]

    results = []
    for i, q in enumerate(qs, 1):
        trace = pipe.query(q["question"], query_id=q["query_id"], run_name=args.run_name,
                           extra={"gold_doc_id": q["gold_doc_id"], "gold_answers": q["answers"]})
        chk = gold_checks(trace["retrieved"], q["gold_doc_id"], q["answers"])
        chk["generate_ms"] = trace["latency_ms"]["generate"]
        results.append(chk)
        flag = "OK  " if chk["answer_in_ctx"] else "MISS"
        rank = chk["gold_rank"] or "-"
        print(f"[{i:3d}/{len(qs)}] {flag} gold_rank={rank!s:2}  {q['question'][:70]}")

    s = summarise(results)
    print(f"\nRun '{args.run_name}' | index '{cfg.index_name()}' | top_k={cfg.top_k} | n={s['n']}")
    print(f"  Recall@k (gold passage retrieved): {s['recall_at_k']:.1%}")
    print(f"  MRR (how high the gold ranks):     {s['mrr']:.3f}")
    print(f"  Answer text present in context:    {s['answer_in_ctx']:.1%}")
    print(f"  Avg generation latency:            {s['avg_generate_ms']:.0f} ms")


if __name__ == "__main__":
    main()
