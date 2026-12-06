"""Step 5: ask one question and see the full trace.

Usage:  python -m scripts.ask "When was the University of Notre Dame founded?"
        python -m scripts.ask "..." --llm_provider none      (retrieval only)
"""
import argparse

from raginsight.config import add_config_args, config_from_args
from raginsight.pipeline import RAGPipeline


def main():
    p = add_config_args(argparse.ArgumentParser())
    p.add_argument("question")
    args = p.parse_args()

    trace = RAGPipeline(config_from_args(args)).query(args.question, run_name="adhoc")

    print(f"\nIndex: {trace['index_name']}\nQuestion: {trace['question']}\n")
    print("Retrieved chunks:")
    for c in trace["retrieved"]:
        print(f"  #{c['rank']}  score={c['score']:.3f}  {c['chunk_id']}")
        print(f"       {c['text'][:160]}...")
    print(f"\nAnswer: {trace['answer']}")
    print(f"Latency (ms): {trace['latency_ms']}")
    print(f"Trace ID: {trace['trace_id']}")


if __name__ == "__main__":
    main()
