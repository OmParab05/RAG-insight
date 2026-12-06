# RAGInsight

**A diagnostic and evaluation framework for Retrieval-Augmented Generation (RAG) pipelines.**

RAGInsight traces a RAG pipeline end to end, scores each stage separately, and identifies *which stage* caused a bad answer: retrieval, chunking, or generation.

---

## The problem

RAG systems often fail without any visible sign. The retriever may fetch irrelevant chunks, chunking may split the answer across two pieces, or the LLM may hallucinate even when it was given good context. Most RAG implementations expose only the final answer, so debugging comes down to guesswork.

## How RAGInsight works

```
 Documents ─► Chunking ─► Embedding + Indexing ─► Retrieval ─► Generation ─► Answer
                 │                                     │             │
                 └──────────────── trace logged at every stage ──────┘
                                         │
                                         ▼
              Evaluation layer: relevance · sufficiency · faithfulness
                                         │
                                         ▼
                      Diagnosis: which stage failed + dashboard
```

| Metric | Question it answers | If low, the fault is in |
|---|---|---|
| Retrieval relevance | Are the retrieved chunks about the question? | Retriever / embedding model |
| Context sufficiency | Does the retrieved context actually contain the answer? | Chunking strategy or top-k |
| Answer faithfulness | Is every claim in the answer supported by the context? | Generator (hallucination) |

To validate the tool, it is run against **deliberately injected failures** (removed gold chunks, mid-sentence cuts, no-context generation) to measure how accurately it attributes each failure to the right stage.

---

## Project status

| Phase | Description | Status |
|---|---|---|
| 0 | Project setup, dependencies, test config | ✅ Done |
| 1a | Pipeline configuration + chunking strategies (fixed-size, sentence-based) | ✅ Done |
| 1b | SQuAD corpus and question set preparation | ✅ Done |
| 1c | Embeddings + vector store (ChromaDB) | ⏳ Next |
| 1d | LLM answer generation (Ollama / API) | ⬜ Planned |
| 2 | Tracing layer + instrumented pipeline + CLI | ⬜ Planned |
| 3 | Evaluation metrics + stage diagnosis | ⬜ Planned |
| 4 | Comparison mode across configurations | ⬜ Planned |
| 5 | Failure injection + detection-accuracy evaluation | ⬜ Planned |
| 6 | Streamlit dashboard | ⬜ Planned |
| 7 | FastAPI backend, Docker, final report | ⬜ Planned |

---

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`, `bge-base-en-v1.5`) |
| Vector database | ChromaDB |
| LLM | Ollama (local, e.g. `llama3.2:3b`) or a hosted API |
| Faithfulness scoring | NLI model (DeBERTa / RoBERTa-MNLI) + LLM-as-judge |
| Dataset | SQuAD v1.1 (validation split) |
| Testing | pytest |
| Dashboard / API (planned) | Streamlit, FastAPI |

---

## Setup

**Requirements:** Python 3.10–3.12 (3.13+ is not yet supported by all ML dependencies), Git, and [Ollama](https://ollama.com) for local generation.

```bash
# 1. Clone
git clone https://github.com/OmParab05/RAG-insight.git
cd RAG-insight

# 2. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# 3. Install CPU-only PyTorch first (avoids a large CUDA download), then the rest
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Pull a local LLM
ollama pull llama3.2:3b
```

---

## Usage (current)

```bash
# Run the test suite
pytest -q

# Build the dataset: 300 SQuAD passages + all their questions with gold labels
python -m scripts.prepare_squad --n_docs 300
```

This produces:

| File | Contents |
|---|---|
| `data/corpus.jsonl` | `{doc_id, title, text}`: the knowledge base to be chunked and indexed |
| `data/questions.jsonl` | `{query_id, question, answers, gold_doc_id}`: test queries with known answers and source passages |

Generated data is git-ignored. Recreate it with the command above.

---

## Project structure

```
RAG-insight/
├── raginsight/
│   ├── config.py          # PipelineConfig: one object per experiment, every field is a CLI flag
│   ├── chunker.py         # Fixed-size and sentence-based chunking
│   └── io_utils.py        # JSONL read/write helpers
├── scripts/
│   └── prepare_squad.py   # Builds corpus + question set from SQuAD
├── tests/
│   └── test_chunker.py    # Chunking unit tests
├── data/                  # Generated datasets (git-ignored)
├── pytest.ini             # Makes the project root importable in tests
├── requirements.txt
└── .gitignore
```

---

## Scope

**In scope:** text-based RAG over PDF / text / markdown documents, single-turn question answering, per-stage evaluation and diagnosis.

**Out of scope (future work):** multi-modal RAG, multi-turn conversational memory, production-scale monitoring, and a plug-in for LangChain / LlamaIndex.