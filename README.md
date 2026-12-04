# RAGInsight

A diagnostic and evaluation framework for RAG pipelines. It traces every stage, scores each one, and identifies the failing stage.

## Milestone 1: instrumented baseline RAG

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # chunker tests
python -m scripts.prepare_squad --n_docs 300           # build corpus + questions
python -m scripts.ingest                               # chunk, embed, index
python -m scripts.ask "When was the University of Notre Dame founded?" --llm_provider none
python -m scripts.run_batch --limit 50 --llm_provider none --run_name retrieval_only
```

LLM options (`--llm_provider`):
- `none`: retrieval only, no LLM needed
- `ollama`: local model (`ollama pull llama3.1:8b`, default `--llm_model llama3.1:3b`)
- `anthropic`: set `ANTHROPIC_API_KEY`, pass `--llm_model <model-name>`

## Layout

| Path | Purpose |
|---|---|
| `raginsight/config.py` | `PipelineConfig`: one object per experiment |
| `raginsight/chunker.py` | Fixed-size and sentence-based chunking |
| `raginsight/embedder.py` | Sentence-Transformers wrapper |
| `raginsight/store.py` | ChromaDB vector store (one collection per index config) |
| `raginsight/generator.py` | Prompt building + LLM call |
| `raginsight/tracer.py` | SQLite trace log |
| `raginsight/pipeline.py` | Instrumented pipeline tying it together |
| `scripts/` | CLI entry points |
