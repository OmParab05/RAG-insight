"""Step 3: turn SQuAD into a RAG corpus + question set with gold labels.

Usage:  python -m scripts.prepare_squad --n_docs 300
Writes: data/corpus.jsonl     {doc_id, title, text}
        data/questions.jsonl  {query_id, question, answers, gold_doc_id}
"""
import argparse

from datasets import load_dataset

from raginsight.io_utils import write_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_docs", type=int, default=300, help="number of unique passages to keep")
    args = p.parse_args()

    ds = load_dataset("rajpurkar/squad", split="validation")

    context_to_id, corpus, questions = {}, [], []
    for row in ds:
        ctx = row["context"]
        if ctx not in context_to_id:
            if len(context_to_id) >= args.n_docs:
                continue
            doc_id = f"d{len(context_to_id):04d}"
            context_to_id[ctx] = doc_id
            corpus.append({"doc_id": doc_id, "title": row["title"], "text": ctx})
        questions.append({
            "query_id": row["id"],
            "question": row["question"],
            "answers": list(set(row["answers"]["text"])),
            "gold_doc_id": context_to_id[ctx],
        })

    write_jsonl("data/corpus.jsonl", corpus)
    write_jsonl("data/questions.jsonl", questions)
    print(f"Wrote {len(corpus)} documents and {len(questions)} questions to data/")


if __name__ == "__main__":
    main()
