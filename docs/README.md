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

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 |
| Chunking | Fixed-size word window, sentence-based packing |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`; `bge-base-en-v1.5` planned for comparison) |
| Vector database | ChromaDB (cosine similarity, one collection per configuration) |
| LLM | Ollama, running locally (`llama3.2:3b`) |
| Tracing | SQLite (`traces.db`): one JSON trace per query |
| Faithfulness scoring (planned) | NLI model (DeBERTa / RoBERTa-MNLI) + LLM-as-judge |
| Dataset | SQuAD v1.1 (validation split) |
| Testing | pytest |
| Dashboard / API (planned) | Streamlit, FastAPI |

---

## Setup

**Requirements:** Python 3.10–3.12 (3.13+ is not yet supported by all ML dependencies), Git, and [Ollama](https://ollama.com).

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

# 4. Pull a local LLM and make sure Ollama is running
ollama pull llama3.2:3b
ollama serve                        # or: sudo systemctl start ollama
```

The `llm_model` value in `raginsight/config.py` must match a name shown by `ollama list`.

---

## Usage

All commands run from the project root. Every pipeline setting (`--chunker`, `--chunk_size`, `--overlap`, `--embed_model`, `--top_k`, `--llm_provider`, `--llm_model`, `--temperature`) can be passed as a flag to `ingest`, `ask` and `run_batch`.

```bash
# Run the test suite
pytest -q

# 1. Build the dataset: 300 SQuAD passages + all their questions with gold labels
python -m scripts.prepare_squad --n_docs 300

# 2. Chunk, embed and index the corpus (default: fixed 200-word chunks, 40-word overlap)
python -m scripts.ingest
python -m scripts.ingest --chunker sentence --chunk_size 120 --overlap 1   # a second index
python -m scripts.ingest --rebuild                                         # recreate an index

# 3. Ask one question and see retrieved chunks, scores, answer, latency and trace ID
python -m scripts.ask "Which NFL team represented the AFC at Super Bowl 50?"
python -m scripts.ask "..." --llm_provider none                            # retrieval only

# 4. Run a batch of questions and get summary metrics
python -m scripts.run_batch --limit 50 --llm_provider none --run_name retrieval_only
python -m scripts.run_batch --limit 50 --run_name baseline
```

| Output | Contents |
|---|---|
| `data/corpus.jsonl` | `{doc_id, title, text}`: the knowledge base |
| `data/questions.jsonl` | `{query_id, question, answers, gold_doc_id}`: test queries with known answers and source passages |
| `chroma_db/` | Vector indexes, one per chunking/embedding configuration |
| `traces.db` | One full trace per query: config, retrieved chunks with scores and ranks, exact prompt, answer, per-stage latency |

**Batch metrics**

| Metric | Meaning |
|---|---|
| Recall@k | Share of questions whose gold passage appears in the top-k results |
| MRR | Mean reciprocal rank of the gold passage (1.0 = always ranked first) |
| Answer in context | Share of questions where a gold answer string appears in the retrieved text |
| Avg generation latency | Mean LLM time per question |

Generated data, indexes and traces are git-ignored. Recreate them with the commands above.

---

## Baseline results (Milestone 1)

50 SQuAD questions, top-5 retrieval, `all-MiniLM-L6-v2`, `llama3.2:3b` on CPU.

| Index | Recall@5 | MRR | Answer in context | Avg generation latency |
|---|---|---|---|---|
| Fixed (200 words, 40 overlap) | 84 % | 0.634 | 98 % | 11.2 s |
| Sentence (120 words, 1-sentence overlap) | 82 % | 0.607 | 96 % | n/a |

Key finding: answer-in-context (98 %) is far higher than gold-passage recall (84 %) because short answers such as team names appear in many passages. A string match alone overstates context sufficiency, which motivates the multi-signal metrics in the evaluation layer.

Full analysis: [docs/results_milestone1.md](docs/results_milestone1.md)

---

## Project structure

```
RAG-insight/
├── raginsight/
│   ├── config.py          # PipelineConfig: one object per experiment, every field is a CLI flag
│   ├── chunker.py         # Fixed-size and sentence-based chunking
│   ├── embedder.py        # Sentence-Transformers wrapper (normalised vectors, cached models)
│   ├── store.py           # ChromaDB vector store: one collection per config, ranked similarity results
│   ├── generator.py       # Grounded prompt + Ollama generation (or 'none' for retrieval only)
│   ├── tracer.py          # SQLite trace storage: save, get by ID, list by run
│   ├── pipeline.py        # Instrumented pipeline: ingest, then query with per-stage timing and tracing
│   └── io_utils.py        # JSONL read/write helpers
├── scripts/
│   ├── prepare_squad.py   # Builds corpus + question set from SQuAD
│   ├── ingest.py          # Chunk, embed and index the corpus for a configuration
│   ├── ask.py             # Ask one question and print the trace
│   └── run_batch.py       # Batch run with Recall@k, MRR, answer-in-context and latency
├── tests/
│   ├── test_chunker.py    # Chunking unit tests
│   ├── test_store.py      # Vector store add / query / reset tests
│   ├── test_generator.py  # Prompt building and provider handling (no LLM needed)
│   ├── test_tracer.py     # Trace save / get / filter-by-run tests
│   ├── test_pipeline.py   # End-to-end pipeline test with a fake embedder
│   └── test_run_batch.py  # Gold-check and summary-metric tests
├── docs/
│   └── results_milestone1.md   # Baseline results and analysis
├── data/                  # Generated datasets (git-ignored)
├── pytest.ini             # Makes the project root importable in tests
├── requirements.txt
└── .gitignore
```

---

## Scope

**In scope:** text-based RAG over PDF / text / markdown documents, single-turn question answering, per-stage evaluation and diagnosis.

**Out of scope (future work):** multi-modal RAG, multi-turn conversational memory, production-scale monitoring, and a plug-in for LangChain / LlamaIndex.