# Milestone 1 results: baseline RAG pipeline

These are the baseline ("before") numbers for RAGInsight. Every later change (Phase 3 metrics, Phase 4 configurations, Phase 5 failure injection) is measured against them.

---

## 1. Experimental setup

| Item | Value |
|---|---|
| Date | 7 December 2026 |
| Dataset | SQuAD v1.1 validation (`rajpurkar/squad`), first 300 unique passages |
| Corpus size | 300 documents |
| Questions evaluated | First 50 of `data/questions.jsonl` (`--limit 50`). All are about Super Bowl 50 and its two teams |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalised) |
| Vector store | ChromaDB, cosine similarity |
| Top-k | 5 |
| LLM | Ollama `llama3.2:3b`, temperature 0 |
| Hardware | CPU only (Fedora Linux), PyTorch CPU build |
| Prompt | "Answer using ONLY the context… otherwise reply: I don't know based on the provided context." |

## 2. Index configurations

| Index name | Chunker | Chunk size | Overlap | Chunks produced |
|---|---|---|---|---|
| `fixed_200_40_all-MiniLM-L6-v2` | Fixed word window | 200 words | 40 words | __ (see note) |
| `sentence_120_1_all-MiniLM-L6-v2` | Sentence packing | 120 words | 1 sentence | 394 |

Note: get the fixed-index count with
`python -c "from raginsight.store import VectorStore; print(VectorStore().count('fixed_200_40_all-MiniLM-L6-v2'))"`

## 3. Batch results (n = 50)

| Run name | Index | LLM | Recall@5 | MRR | Answer in context | Avg generation latency |
|---|---|---|---|---|---|---|
| `retrieval_only` | fixed_200_40 | none | **84.0 %** (42/50) | **0.634** | **98.0 %** (49/50) | n/a |
| `sentence_retrieval_only` | sentence_120_1 | none | 82.0 % (41/50) | 0.607 | 96.0 % (48/50) | n/a |
| `baseline` | fixed_200_40 | llama3.2:3b | 84.0 % (42/50) | 0.634 | 98.0 % (49/50) | **11,247 ms** (≈ 11.2 s) |

**Metric definitions**

| Metric | Definition |
|---|---|
| Recall@5 | Share of questions where the gold passage appears among the top 5 retrieved chunks |
| MRR | Mean of 1 / rank of the gold passage (0 when not retrieved). 1.0 means always ranked first |
| Answer in context | Share of questions where an exact gold answer string appears anywhere in the retrieved text. An early, string-based form of context sufficiency |
| Avg generation latency | Mean LLM time per question, from `trace["latency_ms"]["generate"]` |

### Gold-passage rank distribution (fixed index)

| Gold rank | 1 | 2 | 3 | 4 | 5 | Not retrieved |
|---|---|---|---|---|---|---|
| Questions | 25 | 8 | 6 | 2 | 1 | 8 |

Only half the questions (25/50) have the gold passage ranked first, even though 84 % retrieve it somewhere in the top 5. This explains why MRR (0.634) is well below Recall@5.

## 4. Retrieval misses: gold passage not in top 5 (fixed index)

| # | Question | Answer string in context? | Interpretation |
|---|---|---|---|
| 31 | Which Carolina Panthers player was named Most Valuable Player? | Yes | Answer found in a non-gold passage |
| 33 | What year was the Carolina Panthers franchise founded? | **No** | **True retrieval failure**: neither the gold passage nor the answer was retrieved (in both indexes) |
| 34 | What team did the Panthers defeat? | Yes | Answer found in a non-gold passage |
| 41 | What was the win/loss ratio in 2015 for the Carolina Panthers during their regular season? | Yes | Vocabulary mismatch ("win/loss ratio" vs a record like "15–1"). Also missed in the earlier 50-doc demo |
| 42 | Which Carolina Panthers team member was picked as the team's MVP in 2015? | Yes (fixed) / **No** (sentence) | Sentence chunking lost the answer string |
| 43 | What were the win/loss game stats for the Denver Broncos' regular season? | Yes | Answer found in a non-gold passage |
| 46 | Who is the quarterback for the Panthers? | Yes | Answer found in a non-gold passage |
| 47 | Who did Carolina beat in the NFC championship game? | Yes | Answer found in a non-gold passage |

Seven of the eight misses ask about the **Carolina Panthers**, so their gold passages are consistently outranked by general Super Bowl 50 passages.

## 5. Fixed vs sentence chunking: per-question differences

| Change with sentence chunking | Questions (#) |
|---|---|
| Gold ranked higher | 7 (4→3), 23 (2→1), 30 (2→1), 50 (3→2) |
| Gold ranked lower | 8 (1→2), 10 (1→2), 19 (1→2), 32 (1→2), 37 (3→4) |
| Gold lost entirely | 49 (rank 5 → not retrieved) |
| Answer string lost from context | 42 |

On these 50 questions, sentence chunking is slightly worse overall (−2 pts Recall, −0.027 MRR, −2 pts answer-in-context). Smaller chunks give sharper matches for some questions but scatter supporting text for others.

## 6. Generation observations (`baseline` run)

The batch output shows retrieval checks only. Model answers are stored in `traces.db` and will be scored for faithfulness in Phase 3. To list them:

```bash
python -c "from raginsight.tracer import Tracer; [print(t['query_id'], '|', t['question'][:60], '|', t['answer'][:80]) for t in Tracer().by_run('baseline')]"
```

| # | Question | Gold answer | Model answer | Observation |
|---|---|---|---|---|
| 33 | What year was the Carolina Panthers franchise founded? | __ | __ | Context lacks the answer, so the ideal reply is the refusal sentence. Any year given would be unsupported (a faithfulness test case) |
| __ | __ | __ | __ | __ |

## 7. Key observations

| # | Observation | Evidence | Implication for RAGInsight |
|---|---|---|---|
| 1 | **String-based sufficiency overstates success** | Answer-in-context 98 % vs Recall@5 84 %: for 7 questions the answer string appeared without the gold passage | Short, common answers ("Denver Broncos", "Cam Newton") appear in many passages, so a string match can be coincidental. Phase 3 sufficiency must combine gold-passage retrieval, string match, and an NLI or LLM check of whether the context actually *supports* the answer |
| 2 | **Gold-passage recall is too strict on its own** | The same 7 questions may be genuinely answerable from other passages | Neither check alone is reliable. This justifies multi-signal metrics |
| 3 | **One clear retrieval failure** | Q33 (Panthers founding year) missed in both indexes, with no answer in context | A clean `retrieval_failure` ground-truth case for validating the diagnosis rules |
| 4 | **Topic-cluster bias** | 7/8 misses are Panthers questions | The corpus is dominated by one article (near-duplicate topics). Candidate Phase 4 fixes: `bge-base`, a larger top-k, a cross-encoder re-ranker, hybrid BM25 |
| 5 | **Ranking is weaker than recall** | MRR 0.634. Gold is first for only 25/50 questions | A re-ranker could improve rank without changing recall. Worth testing in Phase 4 |
| 6 | **Fixed 200-word chunks slightly beat 120-word sentence chunks** | 84 % / 0.634 / 98 % vs 82 % / 0.607 / 96 % | Chunk size matters. Phase 4 will sweep sizes and add semantic chunking |
| 7 | **Generation dominates latency** | ≈ 11.2 s per answer vs milliseconds for retrieval. The 50-question run took about 9–10 minutes | Use `--llm_provider none` for retrieval experiments. Keep LLM runs for final evaluation |
| 8 | **Pipeline is deterministic** | `retrieval_only` and `baseline` produced identical retrieval results | Runs are reproducible, which is a requirement for fair configuration comparison |
| 9 | **Similarity scores are often nearly tied** | e.g. 0.630 / 0.623 / 0.620 in the earlier demo | A fixed similarity threshold will be unreliable, so relevance thresholds need calibration |

## 8. Conclusions and next steps

| Finding | Next step |
|---|---|
| Baseline retrieval is solid but not perfect: Recall@5 84 %, MRR 0.634 | Phase 3: formal metrics (sufficiency, relevance, faithfulness) written into each trace as `scores` and `verdict` |
| String-match sufficiency is over-optimistic (98 %) | Commit 8: a sufficiency metric that combines gold rank, answer match and (later) NLI support |
| Fixed-size chunking slightly outperforms sentence chunking; misses cluster on one sub-topic | Phase 4: semantic chunking, `bge-base`, a top-k sweep (3 / 5 / 8), an optional re-ranker |
| Generation is slow (~11 s/answer) and its faithfulness is not yet measured | Phase 3: NLI-based faithfulness. Q33 is the first test case for an unsupported answer |
