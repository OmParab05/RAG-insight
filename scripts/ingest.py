"""Step 4: chunk + embed + index the corpus for a given configuration.

Usage:  python -m scripts.ingest
        python -m scripts.ingest --chunker sentence --chunk_size 120 --overlap 1
        python -m scripts.ingest --rebuild
"""
import argparse

from raginsight.config import add_config_args, config_from_args
from raginsight.io_utils import read_jsonl
from raginsight.pipeline import RAGPipeline


def main():
    p = add_config_args(argparse.ArgumentParser())
    p.add_argument("--corpus", default="data/corpus.jsonl")
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()

    cfg = config_from_args(args)
    docs = read_jsonl(args.corpus)
    n = RAGPipeline(cfg).ingest(docs, rebuild=args.rebuild)
    print(f"Index '{cfg.index_name()}' ready with {n} chunks.")


if __name__ == "__main__":
    main()
