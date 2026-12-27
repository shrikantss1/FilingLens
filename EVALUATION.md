# FilingLens evaluation results

Results by phase, as of 2026-12-26. All tables were generated from the files in `artifacts/results/`, which `scripts/evaluate.py` writes. Rerunning the evaluation reproduces them. The plan is in [README.md](README.md).

## How the results are measured

- **Questions:** the 150 open-source FinanceBench questions (50 each of types `domain-relevant`, `metrics-generated`, `novel-generated`). They point to 84 filings, 12,013 pages in total.
- **Labels:** each question lists its evidence as (filing, page) pairs. Page numbers count from 0 (checked against all 189 evidence passages). A retrieved chunk is a **hit** if it covers one of those pages. A hit means the page is right. It does not check that the chunk holds the answer.
- **Search:** BGE-M3 dense vectors (1,024 dimensions) in Qdrant 1.21.0. Exact search (no HNSW), so the scores reflect the chunks and embeddings, not the index. Top 20 results per question.
- **Metrics**
  - *Recall@k:* the share of a question's evidence pages covered by the top k chunks.
  - *Precision@k:* the share of the top k chunks that touch an evidence page. Most questions have only one or two evidence pages, so it stays low even for a good system.
  - *MRR:* the mean of 1 divided by the rank of the first hit, or 0 if there is none in the top 20.
  - *No hit:* questions where none of the top 20 chunks is on an evidence page.
- **Scopes**
  - *Whole collection:* search every chunk.
  - *With metadata filter:* search only filings matching the company, year and filing type read from the question text. If that matches nothing, search everything.
  - *Right filing known:* search only the filings that hold the evidence. This is an upper bound for what filtering can achieve, not something a real system can do.

With 150 questions, differences of about 0.03 to 0.04 in a score are within noise.

## Phase 1: Baseline

**Setup.** Parsing: Docling, no OCR, 84 documents in 66 minutes. Chunking: Docling's HybridChunker, 512-token limit, tables written as sentences (`Accounts payable, 2018 = 408.`). Each chunk stores company, filing type, period, pages, headings, labels and text. Collection `baseline`: 42,324 chunks, loaded in 49 minutes.

**First check, 3M 2018 10-K only (2 questions).** MRR 0.267. The evidence pages ranked 5th and 3rd. This is an anecdote, not a score.

**Results, all 150 questions**

| Scope | Setup | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Precision@1 | Precision@10 | No hit in top 20 |
|---|---|---|---|---|---|---|---|---|---|
| Whole collection | baseline (sentence tables, 512) | 0.246 | 0.163 | 0.303 | 0.413 | 0.484 | 0.173 | 0.069 | 71 |
| Right filing known (upper bound) | baseline (sentence tables, 512) | 0.355 | 0.230 | 0.433 | 0.564 | 0.723 | 0.247 | 0.123 | 34 |

By question type (whole collection):

| Question type | n | baseline MRR | baseline Recall@10 |
|---|---|---|---|
| domain-relevant | 50 | 0.154 | 0.250 |
| metrics-generated | 50 | 0.244 | 0.490 |
| novel-generated | 50 | 0.340 | 0.500 |
| **All** | 150 | 0.246 | 0.413 |

**Why the 71 questions missed** (whole collection, from `scripts/analyze_misses.py` and `scripts/inspect_misses.py`)

| Cause | Questions |
|---|---|
| Right filing came back, wrong page | 63 |
| Wrong filing, same company | 4 |
| Wrong filing, other company | 4 |

Of the 63 right-filing misses:

- When only that filing is searched, the evidence page ranks 1 to 20 for 31, 21 to 30 for 8, 31 to 50 for 10, 51 to 100 for 10, and beyond 100 for 4.
- The closest page that did come back is 1 to 2 pages away for 22, 3 to 10 pages away for 18, and more than 10 for 23.
- For 25 the evidence page consists only of table chunks.

Patterns seen in 12 examples read by hand (impressions, not counts):

1. The question matches narrative text, but the labelled evidence is a financial statement, for example a liquidity question answered by a discussion section, while the evidence is the balance sheet.
2. Long ratio questions with formula wording drift to other companies.
3. Statement tables lose their identity: a heading like "(In thousands)" instead of "Income statement", dot leaders in older filings, empty section rows.
4. Annual and quarterly filings of the same company get mixed up.

## Phase 2: Retrieval quality (in progress)

### 2a. Metadata filter

`filinglens/query_filter.py` reads the company, year and filing type out of the question with plain rules (no LLM) and builds a Qdrant filter on indexed fields. On the 150 questions:

- A filter was built for 149. A company was found in 147, a year in 140, a filing type in 3.
- The evidence filing passes the filter for 147 of 150. The 3 lost are two forward-looking questions that name FY2023 but are answered from FY2022 filings, and one Pfizer question about an event. I did not tune the rules to rescue them.
- A typical question is narrowed to 2 of 360 filings. Two filters matched nothing and fell back to searching everything.

Baseline chunks, with and without the filter:

| Scope | Setup | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Precision@1 | Precision@10 | No hit in top 20 |
|---|---|---|---|---|---|---|---|---|---|
| Whole collection | baseline (sentence tables, 512) | 0.246 | 0.163 | 0.303 | 0.413 | 0.484 | 0.173 | 0.069 | 71 |
| With metadata filter | baseline (sentence tables, 512) | 0.320 | 0.210 | 0.377 | 0.524 | 0.663 | 0.227 | 0.103 | 42 |
| Right filing known (upper bound) | baseline (sentence tables, 512) | 0.355 | 0.230 | 0.433 | 0.564 | 0.723 | 0.247 | 0.123 | 34 |

The filter closes about two thirds of the gap to the upper bound. The nicknames in the rules (JnJ, AMEX, Coke and similar) were added after seeing how these questions refer to companies, so these filtered scores may be optimistic.

### 2b. Table format and chunk size

Three chunkings of the same 84 parsed documents, each in its own collection:

| Collection | Table format | Size limit | Chunks | Load time | 3M cash flow statement |
|---|---|---|---|---|---|
| `baseline` | sentences | 512 | 42,324 | 49 min | 4 chunks, cut mid-row, no units |
| `md_512` | Markdown | 512 | 35,714 | 36 min | 3 chunks, each with header and units |
| `md_1024` | Markdown | 1024 | 24,934 | 37 min | 1 chunk, the whole statement |

Whole collection and with the filter:

| Scope | Setup | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Precision@1 | Precision@10 | No hit in top 20 |
|---|---|---|---|---|---|---|---|---|---|
| Whole collection | baseline (sentence tables, 512) | 0.246 | 0.163 | 0.303 | 0.413 | 0.484 | 0.173 | 0.069 | 71 |
| Whole collection | md_512 (Markdown tables, 512) | 0.236 | 0.127 | 0.290 | 0.400 | 0.518 | 0.140 | 0.069 | 67 |
| Whole collection | md_1024 (Markdown tables, 1024) | 0.236 | 0.143 | 0.313 | 0.440 | 0.524 | 0.147 | 0.062 | 66 |
| With metadata filter | baseline (sentence tables, 512) | 0.320 | 0.210 | 0.377 | 0.524 | 0.663 | 0.227 | 0.103 | 42 |
| With metadata filter | md_512 (Markdown tables, 512) | 0.310 | 0.180 | 0.370 | 0.532 | 0.671 | 0.207 | 0.101 | 40 |
| With metadata filter | md_1024 (Markdown tables, 1024) | 0.312 | 0.197 | 0.393 | 0.578 | 0.724 | 0.207 | 0.085 | 36 |
| Right filing known (upper bound) | baseline (sentence tables, 512) | 0.355 | 0.230 | 0.433 | 0.564 | 0.723 | 0.247 | 0.123 | 34 |
| Right filing known (upper bound) | md_512 (Markdown tables, 512) | 0.358 | 0.220 | 0.420 | 0.586 | 0.744 | 0.247 | 0.117 | 30 |
| Right filing known (upper bound) | md_1024 (Markdown tables, 1024) | 0.367 | 0.243 | 0.447 | 0.644 | 0.778 | 0.253 | 0.099 | 29 |

By question type, with the filter:

| Question type | n | baseline MRR | baseline Recall@10 | md_512 MRR | md_512 Recall@10 | md_1024 MRR | md_1024 Recall@10 |
|---|---|---|---|---|---|---|---|
| domain-relevant | 50 | 0.200 | 0.333 | 0.199 | 0.287 | 0.182 | 0.363 |
| metrics-generated | 50 | 0.381 | 0.630 | 0.398 | 0.670 | 0.392 | 0.680 |
| novel-generated | 50 | 0.378 | 0.610 | 0.333 | 0.640 | 0.363 | 0.690 |
| **All** | 150 | 0.320 | 0.524 | 0.310 | 0.532 | 0.312 | 0.578 |

**Findings**

- Markdown at 512 tokens is a tie with the baseline.
- At 1024 tokens, recall at greater depth improves: with the filter, Recall@10 goes from 0.524 to 0.578, Recall@20 from 0.663 to 0.724, and the no-hit count from 42 to 36.
- Ranking does not improve. MRR and Recall@1 are flat or slightly lower in every scope.
- With the filter, the evidence page is in the top 20 for 72 to 76% of questions (108 to 114 of 150) yet MRR is only about 0.31, so the right page is often found but ranked low. A reranker targets that gap. This has not been tested.

**Caution.** `md_1024` has bigger chunks, so each covers more of a page and the top 20 hold about twice as much text as at 512. Part of the recall gain may come from retrieving more text. Comparing at equal retrieved text would be fairer, and has not been done. A `triplet_1024` run (sentence tables at 1024) would separate the effect of size from the effect of format. It has not been run.

### 2c. Reranker

A cross-encoder (`BAAI/bge-reranker-v2-m3`) reads each question together with a candidate chunk and scores how well the chunk answers it. The pipeline is: metadata filter, dense search for the top N chunks, rerank those N by the reranker's score, keep the first 20 for scoring. Run on `md_1024` with the filter, all 150 questions. The scores for the top 100 candidates were computed once and cached; smaller shortlists are simulated by cutting the list. As a check, the dense-only row reproduces the filtered `md_1024` numbers in 2b exactly.

| Setup | MRR | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 | Precision@1 | No hit in top 20 |
|---|---|---|---|---|---|---|---|---|
| Dense only (as in 2b) | 0.312 | 0.197 | 0.307 | 0.393 | 0.578 | 0.724 | 0.207 | 36 |
| Rerank the top 10 | 0.388 | 0.273 | 0.393 | 0.497 | 0.578 | 0.578 | 0.293 | 58 |
| Rerank the top 20 | 0.378 | 0.240 | 0.387 | 0.493 | 0.602 | 0.724 | 0.260 | 36 |
| Rerank the top 30 | 0.387 | 0.243 | 0.387 | 0.490 | 0.597 | 0.738 | 0.273 | 34 |
| Rerank the top 50 | 0.380 | 0.240 | 0.380 | 0.482 | 0.616 | 0.707 | 0.267 | 37 |
| Rerank the top 100 | 0.369 | 0.237 | 0.373 | 0.470 | 0.616 | 0.698 | 0.260 | 39 |

The top-10 row returns only 10 chunks, so its Recall@20 and no-hit count are not comparable with the others.

Question by question, against dense only:

| Shortlist | Reciprocal rank higher | Lower | Unchanged |
|---|---|---|---|
| Top 10 | 48 | 39 | 63 |
| Top 20 | 59 | 29 | 62 |
| Top 30 | 62 | 32 | 56 |
| Top 50 | 63 | 38 | 49 |
| Top 100 | 61 | 42 | 47 |

By question type, MRR from dense only to reranking the top 20, 50 and 100:

| Question type | Dense only | Rerank top 20 | Rerank top 50 | Rerank top 100 |
|---|---|---|---|---|
| domain-relevant | 0.182 | 0.235 | 0.223 | 0.207 |
| metrics-generated | 0.392 | 0.425 | 0.443 | 0.433 |
| novel-generated | 0.363 | 0.475 | 0.473 | 0.466 |

How much of the shortlist the reranker uses: Recall@5 reached by the reranker, against the best a perfect reranker could reach from the same shortlist (`scripts/recall_ceiling.py`):

| Shortlist | Best possible Recall@5 | Achieved Recall@5 | Questions with an evidence page in the shortlist |
|---|---|---|---|
| Top 10 | 0.578 | 0.497 | 0.613 |
| Top 20 | 0.724 | 0.493 | 0.760 |
| Top 30 | 0.791 | 0.490 | 0.820 |
| Top 50 | 0.869 | 0.482 | 0.900 |
| Top 100 | 0.958 | 0.470 | 0.967 |

**Findings**

- Reranking the top 20 to 30 raises MRR from 0.312 to 0.378 to 0.387, Recall@1 from 0.197 to about 0.24, and Recall@5 from 0.393 to about 0.49. That is above the roughly 0.04 noise level, and it is higher than the dense-only "right filing known" figure for `md_1024` (MRR 0.367).
- The gain is consistent. At a shortlist of 20, 59 questions rank the evidence higher and 29 lower (62 unchanged). A rough two-sided sign test on those counts gives p of about 0.002, and the gain appears in all three question types. At a shortlist of 10 the comparison is not significant (48 against 39, p of about 0.4).
- Reranking cannot add chunks. Recall@20 and the no-hit count are unchanged at a shortlist of 20 (0.724 and 36). With a shortlist of 50, Recall@20 falls slightly to 0.707, because a right page can be pushed below rank 20. Recall@10 rises a little, from 0.578 to 0.602 to 0.616.
- A larger shortlist does not help. At 100 the pool holds an evidence page for 145 of 150 questions (0.967), and a perfect reranker could reach a Recall@5 of 0.958. The actual reranker gets worse as the shortlist grows: MRR 0.369, Recall@5 0.470, Recall@20 0.698, and 39 questions with no hit, against 0.378, 0.493, 0.724 and 36 at a shortlist of 20. Against dense only, 61 questions rank higher and 42 lower, a weaker result than at 20 (59 against 29).
- The reranker, not the depth of retrieval, is the limit. At every shortlist size it reaches less than half of what a perfect reranker could. More candidates mean more wrong chunks above the right page.
- Cost, measured on this Mac: scoring 50 chunks took a median of 5.9 seconds per question (max 8.2), and 100 chunks took 11.0 seconds (max 14.6). A shortlist of 20 should take about 2.4 seconds, estimated by proportion and not measured. A shortlist of 20 to 30 gives the best results, so there is no reason to rerank more.

**Caution.** One collection, one scope and one model were tested. The shortlist size was chosen by looking at the same 150 questions, so the best size is slightly optimistic. Whether the gain holds on the other chunkings, without the filter, or with a different reranker has not been tested.

### 2d. Hybrid search (dense plus keyword): no improvement

Keyword (BM25) vectors were added to a copy of `md_1024` (collection `hy_md_1024`, same chunks and the same dense vectors, built by `scripts/add_sparse.py`). BM25 scores are stored as Qdrant sparse vectors with the IDF modifier. The tokenizer lowercases and keeps words and figures like `1,577`, drops a short list of stop words, and does no stemming. Hybrid search takes the top 100 chunks from each of dense and keyword search and combines them by reciprocal rank fusion (equal weight), inside Qdrant. The dense row reproduces the `md_1024` results in 2b exactly.

With the metadata filter:

| Mode | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | No hit in top 20 | No hit in top 50 |
|---|---|---|---|---|---|---|---|---|
| Dense | 0.312 | 0.197 | 0.393 | 0.578 | 0.724 | 0.869 | 36 | 15 |
| Keyword (BM25) only | 0.196 | 0.120 | 0.227 | 0.320 | 0.507 | 0.671 | 68 | 41 |
| Hybrid (dense + keyword, RRF) | 0.293 | 0.183 | 0.367 | 0.480 | 0.659 | 0.826 | 44 | 20 |

Without the filter:

| Mode | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | No hit in top 20 | No hit in top 50 |
|---|---|---|---|---|---|---|---|---|
| Dense | 0.236 | 0.143 | 0.313 | 0.440 | 0.524 | 0.714 | 66 | 38 |
| Keyword (BM25) only | 0.110 | 0.067 | 0.157 | 0.173 | 0.283 | 0.377 | 105 | 89 |
| Hybrid (dense + keyword, RRF) | 0.206 | 0.133 | 0.263 | 0.363 | 0.480 | 0.648 | 72 | 47 |

Question by question, with the filter:

| Against dense | Reciprocal rank higher | Lower | Unchanged |
|---|---|---|---|
| Keyword only | 32 | 79 | 39 |
| Hybrid | 21 | 68 | 61 |

MRR by question type, with the filter:

| Question type | Dense | Keyword only | Hybrid |
|---|---|---|---|
| domain-relevant | 0.182 | 0.091 | 0.157 |
| metrics-generated | 0.392 | 0.156 | 0.328 |
| novel-generated | 0.363 | 0.339 | 0.395 |

Could keyword search at least add useful candidates for a reranker? Share of questions where the pool of candidates holds an evidence page (with the filter, `scripts/candidate_pool.py`):

| Candidate pool | Questions | Share |
|---|---|---|
| Dense top 50 | 135 of 150 | 0.900 |
| Keyword top 50 | 109 of 150 | 0.727 |
| Dense top 50 plus keyword top 50 (median 76 chunks) | 139 of 150 | 0.927 |
| Dense top 100 | 145 of 150 | 0.967 |

**Findings**

- Hybrid search is slightly worse than dense search alone: MRR 0.293 against 0.312 and Recall@20 0.659 against 0.724 with the filter. It ranks the evidence higher for 21 questions and lower for 68. Keyword search alone is much weaker (MRR 0.196).
- Novel-generated questions improved (MRR 0.363 to 0.395). With 50 questions this is within noise.
- As a source of extra candidates, keyword search adds 4 questions to the dense top 50. Going deeper with dense search, to the top 100, adds 10.
- The keyword search itself works: a query that uses the statement's own words ("Purchases of property, plant and equipment 3M FY2018") returns the investing cash flow chunk first.
- Likely reasons, not tested: questions say "capital expenditure" while statements use other line item names, and many questions carry formula and instruction wording that matches unrelated chunks.

**Caution.** This is one untuned setup: equal-weight fusion, no stemming and no cleaning of the question text. A different weighting, or keywords taken only from the core of the question, could change the result. That was not tested.

### 2e. Instruction-aware reranker (Qwen3-Reranker-0.6B)

`Qwen/Qwen3-Reranker-0.6B` is a small language model that is asked, for a question and a passage, whether the passage meets the requirement stated in an instruction. The score is the probability that it answers "yes". Because it takes an instruction, it can be told what kind of passage to look for. Two instructions were fixed before any results were seen:

- *default*: "Given a web search query, retrieve relevant passages that answer the query"
- *filing*: "Given a question about a company's SEC filing, find the passage that contains the figures or facts needed to answer it, such as the relevant financial statement lines"

Same pipeline as 2c: metadata filter, dense search for the top N chunks, rerank, keep the first 20. `md_1024`, with the filter, all 150 questions. The top 30 candidates were scored once and cached (for the filing instruction the cache was later extended to the top 50); smaller shortlists are simulated by cutting the list. A 20-question trial (`scripts/try_instruct_reranker.py`) came first; it also confirmed that the model gives the expected scores on its model card's example.

| Setup | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Precision@1 | No hit in top 20 |
|---|---|---|---|---|---|---|---|
| Dense only | 0.312 | 0.197 | 0.393 | 0.578 | 0.724 | 0.207 | 36 |
| bge reranker, top 20 | 0.378 | 0.240 | 0.493 | 0.602 | 0.724 | 0.260 | 36 |
| bge reranker, top 30 | 0.387 | 0.243 | 0.490 | 0.597 | 0.738 | 0.273 | 34 |
| Qwen, default instruction, top 10 | 0.405 | 0.267 | 0.492 | 0.578 | 0.578 | 0.300 | 58 |
| Qwen, default instruction, top 20 | 0.427 | 0.257 | 0.559 | 0.674 | 0.724 | 0.293 | 36 |
| Qwen, default instruction, top 30 | 0.446 | 0.260 | 0.582 | 0.712 | 0.774 | 0.300 | 29 |
| Qwen, filing instruction, top 10 | 0.452 | 0.322 | 0.521 | 0.578 | 0.578 | 0.367 | 58 |
| Qwen, filing instruction, top 20 | 0.463 | 0.296 | 0.584 | 0.694 | 0.724 | 0.333 | 36 |
| Qwen, filing instruction, top 30 | 0.492 | 0.299 | 0.631 | 0.738 | 0.784 | 0.347 | 28 |
| Qwen, filing instruction, top 50 | 0.496 | 0.282 | 0.666 | 0.777 | 0.837 | 0.327 | 21 |

The top-10 rows return only 10 chunks, so their Recall@20 and no-hit counts are not comparable.

Question by question, on identical shortlists (`scripts/compare_rerankers.py`; the MRR and Recall@5 it prints equal the rows above):

| Shortlist | Comparison | Ranked higher | Lower | Same | Sign test p |
|---|---|---|---|---|---|
| Top 20 | Qwen filing against bge | 57 | 27 | 66 | 0.0014 |
| Top 20 | Qwen default against bge | 50 | 31 | 69 | 0.045 |
| Top 20 | Qwen filing against Qwen default | 46 | 25 | 79 | 0.017 |
| Top 30 | Qwen filing against bge | 65 | 28 | 57 | 0.0002 |
| Top 30 | Qwen default against bge | 60 | 29 | 61 | 0.0013 |
| Top 30 | Qwen filing against Qwen default | 47 | 29 | 74 | 0.051 |

MRR by question type:

| Question type | Dense only | bge top 20 | Qwen default top 20 | Qwen default top 30 | Qwen filing top 20 | Qwen filing top 30 |
|---|---|---|---|---|---|---|
| domain-relevant | 0.182 | 0.235 | 0.255 | 0.278 | 0.295 | 0.324 |
| metrics-generated | 0.392 | 0.425 | 0.560 | 0.593 | 0.582 | 0.630 |
| novel-generated | 0.363 | 0.475 | 0.466 | 0.466 | 0.512 | 0.523 |

**Findings**

- The Qwen reranker beats the bge reranker. With a shortlist of 30, MRR is 0.446 (default instruction) and 0.492 (filing instruction), against 0.387, and Recall@5 is 0.582 and 0.631, against 0.490. The gain appears in all three question types, and is largest for metrics-generated questions (MRR 0.392 to 0.630).
- Most of the gain comes from the model, not the instruction. The default instruction already beats bge (p of about 0.001 at a shortlist of 30, about 0.045 at 20). The filing instruction adds a further 0.036 to 0.046 MRR, which is suggestive but borderline (p of 0.017 at 20 and 0.051 at 30).
- Reranking a shortlist of 30 brings pages from ranks 21 to 30 into the top 20: Recall@20 is 0.784 (filing instruction), above dense search's 0.724, and the no-hit count falls from 36 to 28.
- Cost, measured: a median of 6.2 seconds per question for 30 chunks (max 8.5) with the filing instruction, and 6.1 seconds (max 8.4) with the default. That is about 1.7 times slower per chunk than the bge reranker (5.9 seconds for 50 chunks).
- Against the best possible, the Qwen reranker reaches about 80% at a shortlist of 30 (Recall@5 of 0.631 against 0.791), where the bge reranker reached less than half (0.490 against 0.791). Recall@5 is still below the 0.8 target. A shortlist of 30 caps it at 0.791, and 50 caps it at 0.869.

- A shortlist of 50 helps recall further, unlike the bge reranker, which got worse with more candidates. From 30 to 50 chunks, Recall@5 rises from 0.631 to 0.666, Recall@10 from 0.738 to 0.777, Recall@20 from 0.784 to 0.837, and the no-hit count falls from 28 to 21. MRR stays flat (0.492 to 0.496) and Recall@1 drops slightly (0.299 to 0.282). Against dense order, 87 questions rank the evidence higher and 21 lower. The results for shortlists up to 30 were unchanged by the extension.
- Cost of a shortlist of 50, measured: a median of 11.3 seconds per question (max 17.7), against 6.2 seconds for 30. The gains shrink with each step (Recall@5 +0.047 from 20 to 30, +0.035 from 30 to 50). At a shortlist of 50 the reranker reaches about 77% of the best possible Recall@5 (0.666 against 0.869), and Recall@5 is still below the 0.8 target. A shortlist of 100 was not tested; extrapolating the trend suggests about 0.70, which is a guess.

**Caution.** One collection, one scope and only the 0.6B model were tested. The instructions were not tuned, but the shortlist sizes were looked at on the same 150 questions, and several comparisons were run, so the p-values are a rough guide. The instruction comparison in particular is borderline. Whether the gain holds on the other chunkings, without the filter, and for a shortlist of 50, has not been tested.

### 2f. Larger instruction-aware reranker (Qwen3-Reranker-4B): a 44-question check

`Qwen/Qwen3-Reranker-4B` is about 7 times larger than the 0.6B model of 2e (7.5 GB in half precision; it was loaded in bfloat16 on this Mac, 24 GB of memory). Scoring all 150 questions would take about 80 minutes, so this is a shorter check, with the filing instruction only: a random sample (seed 0) of 40 of the 123 questions that have an evidence page in the dense top 30, in random order, plus 4 questions from an earlier 5-question trial. The 27 questions with no evidence page in the shortlist are left out, because no reranker can change them. Everything else is as in 2e: `md_1024`, with the filter, shortlists of 20 and 30. All four rerankers are compared on these same 44 questions (`scripts/compare_rerankers.py`).

These numbers are not comparable with the full-set tables above, because the sample leaves out the questions no reranker can help.

| Reranker | MRR, shortlist 20 | Recall@5, shortlist 20 | MRR, shortlist 30 | Recall@5, shortlist 30 |
|---|---|---|---|---|
| bge | 0.458 | 0.591 | 0.468 | 0.591 |
| Qwen 0.6B, default instruction | 0.507 | 0.667 | 0.515 | 0.667 |
| Qwen 0.6B, filing instruction | 0.535 | 0.652 | 0.564 | 0.720 |
| Qwen 4B, filing instruction | **0.668** | **0.731** | **0.670** | **0.731** |

Question by question, on the same 44 questions:

| Shortlist | Comparison | Ranked higher | Lower | Same | Sign test p |
|---|---|---|---|---|---|
| Top 20 | Qwen 4B against bge | 23 | 5 | 16 | 0.0009 |
| Top 20 | Qwen 4B against Qwen 0.6B (filing) | 18 | 6 | 20 | 0.023 |
| Top 30 | Qwen 4B against bge | 25 | 5 | 14 | 0.0003 |
| Top 30 | Qwen 4B against Qwen 0.6B (filing) | 18 | 8 | 18 | 0.076 |

The 4B model on its 40 sampled questions alone, against dense order:

| Setup | MRR | Recall@1 | Recall@5 | Recall@10 | Recall@20 | No hit in top 20 |
|---|---|---|---|---|---|---|
| Dense only | 0.360 | 0.212 | 0.463 | 0.692 | 0.867 | 3 |
| Rerank the top 20 | 0.685 | 0.496 | 0.754 | 0.829 | 0.867 | 3 |
| Rerank the top 30 | 0.687 | 0.483 | 0.754 | 0.892 | 0.967 | 0 |

At a shortlist of 30, 29 of these 40 questions rank the evidence higher than dense order does, 3 lower and 8 the same.

**Findings**

- The 4B model ranks the evidence higher than the 0.6B model: MRR 0.670 against 0.564 at a shortlist of 30, and 0.668 against 0.535 at 20. Question by question it is higher for 18 and lower for 8 at 30 (p of 0.076) and higher for 18 and lower for 6 at 20 (p of 0.023), so the difference is suggestive but not clear-cut on 44 questions. Against bge it is clearly better (p of 0.0003).
- The gain is in ranking, not recall. At a shortlist of 30, Recall@5 is 0.731 for the 4B model and 0.720 for the 0.6B model. For the answering step, where Recall@5 matters more than MRR, the 4B model adds little.
- Cost, measured on this Mac: a median of 41.1 seconds per question for 30 chunks (max 51.6), against 6.2 seconds for the 0.6B model, about 6.6 times slower. A 5-question trial took 29.4 seconds per question. Memory pressure (swap nearly full) probably contributed to the longer time, which was not tested.
- With this cost and little Recall@5 gain, the 0.6B model with the filing instruction remains the practical choice here. The 4B model could be worth it on faster hardware.

**Caution.** 44 questions is small. Only the filing instruction, one collection and one scope were tested, and the 4B model was not run on all 150 questions. The sample is random, but the comparison was read while the run was in progress, so the 40-question stopping point was chosen in advance and not by the results.

## Phase 3: SEC EDGAR (in progress)

Not scored against the question set: HTML filings have no page numbers, so the page labels cannot be used. These are checks that the pipeline reads EDGAR filings correctly.

### 3a. Access check (3M 2018 10-K)

`scripts/edgar_check.py` found 3M (CIK 66740), listed its 10-K filings and matched the dataset's PDF to EDGAR by the accession number in its link (0001558370-19-000470). The 10 MB HTML holds the same capital spending figure as the question set's evidence, "Purchases of property, plant and equipment (PP&E) $ (1,577)", and all 21 Item headings. It took 3 requests (1.6 seconds), and a rerun made none. Only 40 of the 360 dataset links contain an accession number, so filings we already hold are matched to EDGAR by company, form type and period instead.

### 3b. HTML parser (`filinglens/html_parse.py`)

Docling reads EDGAR HTML quickly (4 seconds for the 10 MB 3M file, against 77 seconds for its PDF), and keeps the tables, but EDGAR marks headings with styling and not heading tags, so on its own it finds no sections. The parser makes four repairs before and after Docling: bold, short, standalone lines become headings; PART and Item lines become headings even without bold; PART and Item lines that only repeat the current section (running page headers) are removed; and the `$`, `%` and `)` cells and empty columns of tables are merged or dropped.

3M 2018 10-K, HTML against the PDF of the same filing (Markdown tables, 1024-token chunks):

| | HTML | PDF |
|---|---|---|
| Chunks | 274 | 344 |
| Median tokens per chunk | 522 | 395 |
| Chunks with a heading | 274 | 343 |
| Item headings found | 21 of 21 | 21 of 21 |
| Cash flow statement | 4 columns (label and three years), title kept | the same |

Chunks holding the capital spending row: 3. In a content check (not page labels), the first chunk holding "(1,577)" next to "Purchases of property" ranked 1st for the capital spending question, and the first chunk holding "8,738" next to the property, plant and equipment line ranked 5th for the net PP&E question.

Latest 10-K of four other companies (`scripts/html_survey.py`, 8 requests in total):

| Company | Size | Parse time | Tables | Headings | Items found | Chunks with an Item |
|---|---|---|---|---|---|---|
| Apple | 1.7 MB | 1 s | 68 | 146 | 21 of 21 | 178 of 196 |
| Microsoft | 8.6 MB | 4 s | 88 | 178 | 21 of 21 | 196 of 203 |
| JPMorgan | 12.9 MB | 6 s | 679 | 536 | 18 of 21 | 106 of 755 |
| Walmart | 2.3 MB | 1 s | 109 | 122 | 0 of 21 | 0 of 208 |

**Findings**

- Apple, Microsoft and 3M parse well. Statement tables come out with a label column and the years, and every chunk has a section heading.
- JPMorgan organises its 10-K by topic, not by Item, so only 106 of 755 chunks fall under an Item. Walmart's body has no "Item N" headings at all: "Item N" appears only in its table of contents and in cross-references, so no Item is found. Both still get section headings from bold text, so their chunks are usable; they just have no Item to filter on. Matching standard Item titles ("Risk Factors", "Legal Proceedings") against the headings in order could fix Walmart. That is not built.
- Two bugs were found by running on real filings and fixed: the title of a financial statement spans three bold lines and the last one replaced the others (they are now merged), and Microsoft repeats "PART II" and "Item 8" at the top of every page, which split chunks (the repeats are now removed).
- Stray spaces inside words ("Cash Flow s") come from the filing itself and are not fixed.

### 3c. Filing registry and watchlist

`filinglens/registry.py` records each filing once, by accession number, with its status, attempts, errors and EDGAR's acceptance time. `scripts/discover_filings.py` found the 10-K and 10-Q filings (and their amendments) of the watched companies. Run twice on five companies since 2026-10-01 it recorded 5 filings the first time and 0 the second.

The watchlist (`config/watchlist.csv`) maps the dataset's 40 companies to EDGAR CIKs: 23 from the dataset's own links, 14 from EDGAR's ticker list and 3 by hand (AMD, Activision Blizzard and Foot Locker), and each was checked against EDGAR's name for it. 38 are active filers. Activision Blizzard (last filing 2023) and Foot Locker (last filing September 2025) no longer file.

How much would the live feed carry? All 38 active companies, filings since 2026-01-01: 151 filings (112 10-Qs, 38 10-Ks, 1 amendment). The busiest day had 5 filings. A typical 10-K is about 200 to 300 chunks here, so one filing is about 30 seconds of embedding on this Mac (an estimate).

The one amendment, AMD's 10-K/A filed 2026-02-04, was linked to its original, filed the same day. It is partial: 91 chunks in Items 7 and 15 only, against 295 chunks in all 21 Items for the original. Replacing the original with it would lose 19 Items, so an amendment must replace the original by Item, as planned for phase 6. (I did not read why it was filed.)

### 3e. Live collection and amendments

`scripts/live_feed.py` took 7 filings from the registry into a new `live` collection: 3M, Apple, JPMorgan, Microsoft and Walmart (latest 10-K or 10-Q), plus AMD's 10-K and its partial 10-K/A. All 7 were embedded, none failed, and the collection holds 1,349 chunks. Each filing took 12 to 57 seconds from download to searchable (median about 20; on the second pass the first five were already downloaded), at about 7.5 chunks per second overall on this Mac. The 5 filings from the first run were processed a second time after a fix, with no duplicates (chunk IDs come from the accession and the content).

- **A problem found by checking:** the dataset labels filings by the company's fiscal year, but the first version labelled them by the calendar year of the period end. For Microsoft's quarter ending 2026-09-30 (fiscal 2027 Q1) and Walmart's ending 2026-10-31 (fiscal 2027 Q3), that would have made a question about "FY2027" find nothing. The filings state their fiscal year and period in their own XBRL cover tags, so the parser now reads them: `doc_period` is the fiscal year and `fiscal_period` is Q1, Q2, Q3 or FY.
- **Amendments by Item, on the real AMD pair:** the 10-K (294 chunks in the collection) and its 10-K/A (91 chunks, Items 7 and 15 only), filed the same day. After the amendment, 80 of the original's chunks, 27 in Item 7 and 53 in Item 15, are flagged `is_current = false`; its other 214 chunks stay current. A search for AMD's FY2025 results returns only the amendment's chunks. With the superseded chunks included, the original's chunk ranks first (0.669 against 0.668), so without the flag the replaced text would have answered. Replacement works in either order of arrival, for amendments filed the same day (an amendment outranks its original), and for a second amendment; these are covered by unit tests.
- **Questions to the live collection** about Microsoft (FY2027 Q1), Walmart (FY2027 Q3) and Apple (FY2026) returned chunks from the right filing and the right kind of section, such as the net sales tables in Apple's MD&A. These cannot be scored: new filings have no labels.
- **Freshness lag:** the time from EDGAR accepting a filing to it being searchable is recorded per filing. It was not measured: these filings were weeks old when processed (the script printed a median of over 1,000 hours). It will be meaningful once the watcher runs continuously and catches filings as they arrive.
- **Not done:** the watcher has been run in single cycles only, never continuously. AMD's three 10-Qs are recorded in the registry and not yet ingested. Companies outside the 40 watched are not recognised in questions.

**Caution.** Five companies were tried, all large filers with inline XBRL. Smaller filers and filings from before about 2009 (plain text) were not tried. The heading rules are text patterns and may need adjusting for other filing agents.

## Phase 4: Qdrant tuning

**What the data is.** Real collections are small (25,000 to 42,000 chunks), so the speed, build-time and memory tests use bigger collections made of the 24,934 real `md_1024` vectors plus synthetic ones, each a random blend of two real vectors with a little noise (`scripts/scale_vectors.py`): 100,000 vectors are 75% synthetic and 200,000 are 87.5% synthetic. These show timing and trends only. Retrieval scores use the real collection. Qdrant ran in Docker with 12 CPUs and 7.75 GiB of memory. ANN recall is the share of the exact search's top 10 or 20 that the index returns. The queries are the 150 question vectors plus 350 noisy copies of real chunk vectors, sent one at a time, and latency is measured at the client.

### 4a. HNSW settings (100,000 vectors)

Nine indexes, all combinations of `m` (8, 16, 32) and `ef_construct` (64, 128, 256). ANN recall@10 with no filter, at five search efforts (`hnsw_ef`):

| `m` | `ef_construct` | Index build | Effort 16 | 32 | 64 | 128 | 512 |
|---|---|---|---|---|---|---|---|
| 8 | 64 | 8 s | 0.916 | 0.947 | 0.973 | 0.984 | 0.994 |
| 8 | 128 | 10 s | 0.928 | 0.959 | 0.977 | 0.987 | 0.993 |
| 8 | 256 | 14 s | 0.936 | 0.963 | 0.980 | 0.989 | 0.993 |
| 16 | 64 | 6 s | 0.954 | 0.972 | 0.985 | 0.991 | 0.994 |
| 16 | 128 | 10 s | 0.952 | 0.975 | 0.989 | 0.992 | 0.994 |
| 16 | 256 | 12 s | 0.958 | 0.978 | 0.989 | 0.992 | 0.995 |
| 32 | 64 | 6 s | 0.956 | 0.978 | 0.986 | 0.991 | 0.995 |
| 32 | 128 | 8 s | 0.964 | 0.981 | 0.988 | 0.991 | 0.994 |
| 32 | 256 | 12 s | 0.966 | 0.985 | 0.993 | 0.994 | 0.995 |

- At 100,000 vectors the settings barely matter. They change recall only at low search effort (0.916 to 0.966 at effort 16). From effort 128 up, all nine are within 0.984 to 0.994. Qdrant's defaults (`m` 16, `ef_construct` 128) give 0.989 at effort 64.
- p95 latency was 2.5 to 3.9 ms at effort 64 and 4.7 to 6.1 ms at effort 512, with no clear pattern across settings.
- Index build time was 6 to 14 seconds, with `ef_construct` 256 the slowest. Differences of one or two seconds are within the 2-second polling of the measurement. For reference, uploading 100,000 vectors took about 27 seconds. On the real 24,934 vectors the index took 2.0 seconds (upload 7 s), and recall at effort 64 was 0.994.
- Searches with the company, year and filing-type filter had ANN recall of 0.997 to 1.000 for every setting, so the filter keeps most of our queries off the approximation. I assume Qdrant scans the small filtered set directly; I did not check that.
- Memory was not compared. Docker's figure for the container (1.27 to 1.76 GB) showed no pattern, because Qdrant memory-maps its files.

### 4b. Vector compression (100,000 vectors, `m` 16, `ef_construct` 128, effort 64)

ANN recall@10 with no filter, with the compressed scores alone, with the best candidates re-scored against the original vectors, and with 4 times as many candidates re-scored:

| Compression | Bytes per vector searched | No re-scoring | Re-scored | Re-scored, 4 times the candidates | Index build |
|---|---|---|---|---|---|
| None | 4,096 | 0.987 | | | 8 s |
| Scalar (8 bit) | 1,024 | 0.960 | 0.985 | 0.988 | 6 s |
| Binary (1 bit) | 128 | 0.742 | 0.947 | 0.975 | 4 s |
| Product, 16 times smaller | 256 | 0.859 | 0.986 | 0.988 | 76 s |
| Product, 32 times smaller | 128 | 0.744 | 0.960 | 0.972 | 42 s |

- Re-scoring is what keeps recall. Scalar compression with re-scoring is almost free (0.985 to 0.988 against 0.987), at a quarter of the memory for searching. Binary with 4 times oversampling keeps 0.975 at one thirty-second. Product quantization at 32 times (0.972) is no better than binary at the same size, and its index took 42 seconds to build against 4.
- Filtered searches need re-scoring even more: without it, filtered ANN recall@10 fell to 0.959 (scalar), 0.601 (binary), 0.822 (product, 16 times) and 0.684 (product, 32 times). With re-scoring it was 0.995 to 1.000.
- Latency did not change (1.7 to 3 ms): at this size everything is in memory. Any speed gain from compression would show only when the data does not fit in memory, which was not measured.
- Memory for searching, from arithmetic, per million vectors: 4.1 GB uncompressed, 1.0 GB scalar, 0.26 GB product at 16 times, 0.13 GB binary or product at 32 times, excluding the graph. To realise the saving the original vectors must be kept on disk, and re-scoring then reads them from disk. That cost was not measured. Actual memory was not measured either, and the disk sizes are not comparable (leftover logs and unmerged files).

### 4c. Retrieval scores with an approximate index (real data)

The 150 questions on the real `md_1024` collection (24,934 chunks), copied into collections with each setting, against exact search. With the metadata filter:

| Setting | MRR | Recall@10 | Recall@20 | No hit | Against exact, question by question |
|---|---|---|---|---|---|
| Exact search | 0.312 | 0.578 | 0.724 | 36 | |
| HNSW, efforts 16, 64 and 256 | 0.312 | 0.578 | 0.724 | 36 | all 150 identical |
| Scalar, re-scored | 0.312 | 0.578 | 0.724 | 36 | all 150 identical |
| Product, 16 times, re-scored 4 times | 0.312 | 0.578 | 0.724 | 36 | all 150 identical |
| Binary, re-scored 4 times | 0.313 | 0.578 | 0.724 | 36 | 1 higher, 149 identical |
| Binary, no re-scoring | 0.300 | 0.481 | 0.656 | 46 | 29 higher, 55 lower |

Without the filter, exact search gave MRR 0.236, Recall@10 0.440 and Recall@20 0.524. HNSW at effort 64 gave 0.237, 0.440 and 0.538, and binary without re-scoring gave 0.229, 0.399 and 0.516.

- An approximate index does not improve on exact search, and costs nothing measurable at effort 64 or higher. Compression costs nothing when the best candidates are re-scored. Binary compression without re-scoring should not be used.
- Without the filter, low-effort HNSW looked slightly better than exact (at effort 16, 25 questions ranked the evidence higher and 6 lower; Recall@20 0.538 against 0.524). My explanation, which I have not tested, is that an approximate search sometimes drops a chunk from the top 20 at random; most top-20 chunks are not evidence, so the dropped chunk is usually a wrong one, and a lower-ranked chunk moves into the window. It is an effect of the 20-result window, not better search. At effort 256 it disappeared.

### 4d. Switching a collection behind an alias

An alias pointed at `md_1024`; 20 searches per second ran for 60 seconds, and in one request (delete the alias and create it again) it was switched to `md_512`, then back to `md_1024`. Of 1,201 searches, 0 failed, 0 came back empty and 0 matched neither collection. Before the first switch every attributable answer came from `md_1024` (254), between the switches from `md_512` (254), and after the second from `md_1024` (253). The switch requests took 9 and 6 ms, and latency near them (max 15.1 and 16.2 ms) was no higher than elsewhere (p95 15.0 ms). 95 of the 150 questions return a different top result in the two collections, so only those could be attributed. A switch to a collection made with a different embedding model also has to switch the model that embeds the questions; that was not tested.

### 4e. Recall after heavy upserts

An index was built on 100,000 vectors, indexing was set back to Qdrant's default threshold, and 100,000 more vectors were added in batches of 1,000, 34 seconds without compression and 31 with scalar compression (about 3,000 vectors a second). One second after the last batch the collection was green with all 200,000 vectors indexed, and ANN recall@10 against exact search over all the data was 0.990 without compression and 0.988 with scalar compression and re-scoring, the same as at 100,000 (0.987 and 0.985). p95 latency was 3.3 and 2.5 ms. The optimizer kept up with this rate, so the interim state I wanted to measure, where new vectors sit in an unindexed segment, was never visible. The added vectors are blends of the same real vectors, so there was no change in the data's distribution, and compression with a real change was not tested. A faster burst, for example parallel uploads, was not tried. The live feed adds about 10 vectors a second at most.

### Not done in phase 4

- **1,000,000 vectors: skipped by decision.** A full grid there would have taken about 85 minutes (an estimate, not measured), and its data would be synthetic. From the 25,000 and 100,000 results (index time 2 s and 8 s), I would expect about 1 to 3 minutes per index, but build time, memory and recall at that size are not measured. The settings may matter more there than at 100,000.
- Memory use, speed with the original vectors on disk, and the cost of re-scoring from disk.
- A real change in the data (new filings of a different kind) added to an index.
- Switching to a collection made with a different embedding model.

## Phase 5: Qdrant on Kubernetes

**Setup.** A local `kind` cluster (one control node and three worker nodes, each a Docker container) inside Docker's VM (12 CPUs, 7.75 GiB), with the official Qdrant Helm chart (1.21.0, Qdrant v1.21.0): 3 pods in one Qdrant cluster, one per worker, each with a 5 GiB volume, a request of 1 CPU and 1 GiB, a limit of 2 CPUs, an API key, and at most one pod down at a time during upgrades (`deploy/k8s/values.yaml`). Idle, a pod used 83 to 127 MiB. The data is the 200,000-vector test set from phase 4: the 24,934 real `md_1024` vectors plus synthetic blends, with company, doc_period and doc_type as payload. The synthetic share is 87.5%, so the results show how the cluster behaves, not how fast real filings are searched. Everything runs on one machine, so there is no real network between nodes, one disk, and the load generator shares the same 12 CPUs.

### 5a. Three layouts of the same data

| Layout | Shards | Where they sit | Upload | Indexed with HNSW |
|---|---|---|---|---|
| Single | 1 shard, 1 copy | one pod | 53 s | 200,000 of 200,000 |
| Automatic | 6 shards, 2 copies each (a point goes to a shard by the hash of its id) | 12 copies, 4 on each pod | 55 to 63 s | 199,075 to 200,000 |
| By company | custom sharding, 32 shard keys (one per company), 2 copies each | 64 copies over the 3 pods | 60 s | 153,698 of 200,000 |

In every layout, the top 20 of all 500 unfiltered queries and all 149 filtered queries, with exact search, had the same similarity scores as a direct numpy calculation over the vector file (`scripts/cluster_check.py`), so replication and routing return the right chunks. On the company layout this also held when the search named the company's shard key. In the company layout, a shard below Qdrant's indexing threshold (about 5,000 vectors) never gets an HNSW index and is scanned instead; most companies are below it.

### 5b. A memory limit that was too small

The first load test used a limit of 1.5 GiB per pod. The single-shard layout puts all 0.82 GB of vectors on one pod, and that pod sat at 1,535 of 1,536 MiB, hit its limit 388,000 times, and read 36 million file pages back from disk because the memory-mapped vectors kept being evicted. Throughput was 1 clients 60 per second (p95 58.5 ms), 2 clients 80 per second (p95 78.6 ms), 4 clients 108 per second (p95 98 ms), 8 clients 90 per second (p95 177.9 ms), 16 clients 102 per second (p95 305.4 ms), 32 clients 98 per second (p95 515.4 ms), 64 clients 99 per second (p95 943.9 ms) for the filtered questions, against 858 per second at 1 client once the pods had 3 GiB. I stopped that run, kept its partial results (`phase5_loadtest_1p5gib_partial.jsonl`), and raised the limit to 3 GiB for all the tests below. A pod needs well over the size of its vectors in memory.

### 5c. Load test (3 GiB per pod, HNSW search effort 64, top 20)

A load generator pod inside the cluster sent searches to the Qdrant service, which spreads connections over the pods, using gRPC, at 1, 2, 4, 8, 16, 32 and 64 concurrent clients (15 seconds each after 5 of warm-up). "Questions" are the 149 FinanceBench questions that have a metadata filter, each with its filter; "no filter" uses all 500 query vectors. Cells show throughput in searches per second / p95 latency in ms. No search failed (0 errors in 994,075), and the load generator never used more than 1.14 of its 3 cores, so it was not the limit.

| Setup | 1 client | 8 clients | 64 clients | Peak throughput | Highest throughput with p95 at or under 100 ms | Cores used at the peak | CPU per search |
|---|---|---|---|---|---|---|---|
| One shard on one pod, questions with filters | 858 / 1.7 | 2382 / 4.6 | 2358 / 40.6 | 2382 (at 8) | 2382 (at 8 clients) | 2.4 | 1.0 ms |
| One shard on one pod, no filter | 1135 / 1 | 2415 / 4.2 | 2396 / 40.1 | 2415 (at 8) | 2415 (at 8 clients) | 2.4 | 1.0 ms |
| Automatic: 6 shards, 2 copies, questions with filters | 956 / 1.3 | 1574 / 29.7 | 1614 / 64.1 | 1631 (at 32) | 1631 (at 32 clients) | 4.4 | 2.7 ms |
| Automatic: 6 shards, 2 copies, no filter | 740 / 1.5 | 963 / 32.8 | 1027 / 81.3 | 1027 (at 64) | 1027 (at 64 clients) | 4.3 | 4.1 ms |
| By company (32 shard keys), questions with filters, searching all shards | 627 / 2 | 228 / 147.5 | 161 / 706.2 | 1078 (at 2) | 1078 (at 2 clients) | 4.0 | 3.7 ms |
| By company, questions with filters, naming the company's shard key | 925 / 1.4 | 347 / 118.7 | 4178 / 32.3 | 4178 (at 64) | 4178 (at 64 clients) | 3.4 | 0.8 ms |
| By company, no filter (all 32 shards) | 5 / 241.7 | 7 / 1520 | 15 / 6828.6 | 15 (at 64) | none | 1.6 | 107.3 ms |

CPU per search is the Qdrant pods' total CPU use divided by throughput at the peak.

**Findings**

- **At this data size, one shard on one pod is the fastest layout that searches everything.** It served about 2,400 searches per second with p95 under 5 ms up to 8 clients and 41 ms at 64, limited by the 2 CPUs of the one pod that holds the shard (the pods together used 2.4 cores). The automatic layout, whose every search goes to all 6 shards, peaked at 1,631 (with filters) and 1,027 (no filter) per second, because each search costs about 2.7 to 4 ms of CPU against 1 ms. At light load all three answer in about 1 ms.
- **Sharding by company, with the company named, was the most efficient: 4,178 searches per second at p95 32 ms**, 1.75 times the single pod and 2.6 times the automatic layout, using 0.8 ms of CPU per search, because a search touches one shard. Two of its seven levels ran far slower for a reason I did not find (176 per second at 2 clients and 347 at 8, with p95 of 58 and 119 ms, between levels that reached 3,430 and 4,023). I did not repeat the run, so treat 4,178 as a peak with unexplained instability.
- **Searches that cannot name a shard are very costly in the company layout.** Without naming the company, a search goes to all 32 shards (64 copies): throughput was 1,078 per second at 2 clients and then fell to about 200, with p95 above 100 ms from 8 clients and 706 ms at 64. With no filter it managed 5 to 15 searches per second at p50 of 183 ms or more. That layout suits traffic where a question names its company, which is most of the question set (147 of the 149 filtered questions) but not every search, and questions comparing companies would need several shard keys.
- **Replication and spreading cost throughput at this size, and give memory and failure headroom.** The sharded layouts do not pay off in speed on 200,000 vectors. Their value is that no one pod must hold all the data, and that a pod can fail, which is the next test.

**Not done in phase 5:** killing a pod and a rolling upgrade during load (skipped by decision); memory use per layout under load (only the idle figure and the 1.5 GiB failure were recorded); repeating the routed run to see whether its dips come back; year-based sharding; a cluster over real separate machines.

## Phase 6: Frequent updates (in progress)

The live feed's work is split in two: a watcher that finds new filings and puts them on a Kafka queue, and workers that take them off, ingest them (download, parse, embed, store, hide a replaced original's chunks) and update the registry. Kafka runs as one broker in Docker (`apache/kafka` 3.9, about 0.5 GB). Messages are keyed by the company's CIK, so one company's filings, such as an original and its amendment, go to one worker and are handled one at a time. A worker commits a message only after the filing is done, so a crash makes it come again, and processing a filing twice is harmless (the chunk IDs come from the content). Workers run on the Mac, not in Docker, because a container cannot use the Mac's GPU. The watcher polls EDGAR's all-filers "latest filings" feed, so the number of requests does not grow with the number of watched companies.

**Measured**

- **A first trial:** 5 filings through one worker: 588 chunks in 90 seconds (6.5 chunks per second), none failed.
- **A crash test:** 2 workers, 8 filings (1,523 chunks), and one worker killed outright (SIGKILL) about 50 seconds in, while working on a filing. All 8 filings ended up embedded exactly once: none failed, none missing and none duplicated in Qdrant. The whole run took 211 seconds. The killed worker's filing was given to the other worker by Kafka.
- **A bug found by checking:** one filing had 135 chunks in Qdrant but 145 in the registry, because chunks with identical text (a repeated page header) get the same ID and collapse into one. The ingest step now keeps one of each and records the count it stored.

**Built, tested with unit tests, and not run at scale**

- A burst test (`scripts/burst_test.py`) that replays filings through Kafka with 1, 2 or 3 workers and reports filings per hour, queue wait and processing time, and failures, and an overnight script (`scripts/overnight_phase6.py`) that chains a scaling test on 40 filings, a replay of 151, and a 3-hour stability run. **It was started and then stopped by the user soon after it began because the laptop was short of memory** (23 of 24 GB in use, 10.7 of 12.3 GB of swap, CPU 89% idle). No scaling, replay or stability results exist. Each extra worker adds about 1.7 GB of memory (the embedding model), so the 3-worker step was the concern.
- A status script (`scripts/feed_status.py`) that reports freshness lag (EDGAR accepting a filing to it being searchable), queue wait, work time, failures and queue depth. Freshness lag has not been measured: late December brings almost no filings from the watched companies, and the replay is the only way to measure the pipeline's own delay.

**Not done in phase 6:** the scaling, replay and stability runs; cross-collection search (a question like "compare 2023 and 2026" needs both the dataset collection and `live`, so it would search both and merge, with one sub-search per year); the embedding-model switch with the alias swap; amendments with several workers at scale beyond the unit tests.

## Limits of these results

- 150 questions is a small set. Differences of a few points are within noise, and no significance tests were run.
- A hit is a page match, not an answer check. Chunks spanning two pages count both pages.
- The question types are not independent samples of real use. FinanceBench questions often name the company and year, which the filter relies on.
- A figure that appears on a page other than the labelled one still counts as a miss.
- All scores use exact search. Approximate (HNSW) search has not been evaluated yet.

## Not yet measured

Weighted or tuned hybrid search, the reranker on `baseline`, `md_512` and without the filter, the 4B instruction-aware reranker on all 150 questions and with the default instruction, an 8B one, other reranker models, the Qwen reranker on the other chunkings, without the filter and with a shortlist of 100, cleaning of question wording, further table-aware chunking (titles, units in each row, dot leaders), content-based scoring, Qdrant at 1,000,000 vectors, failure and upgrade tests of the Kubernetes cluster (skipped by decision), worker scaling and burst throughput, freshness lag on real arrivals, and the Milvus comparison (phases 7 and 8 were skipped by decision).

## Reproducing

```sh
uv sync && docker compose up -d
uv run python scripts/parse_docs.py                                   # parse 84 PDFs
uv run python scripts/load_all.py                                     # baseline collection
uv run python scripts/load_all.py --collection md_512  --table-format markdown --max-tokens 512
uv run python scripts/load_all.py --collection md_1024 --table-format markdown --max-tokens 1024
uv run python scripts/evaluate.py baseline                            # writes artifacts/results/<collection>.json
uv run python scripts/analyze_misses.py                               # why questions missed
uv run python scripts/rerank_eval.py md_1024 --depth 100              # reranker, writes artifacts/rerank/ and a results file
uv run python scripts/recall_ceiling.py md_1024                       # best possible against achieved Recall@5
uv run python scripts/rerank_eval.py md_1024 --reranker qwen --instruction filing --depth 30    # Qwen reranker
uv run python scripts/rerank_eval.py md_1024 --reranker qwen --instruction default --depth 30
uv run python scripts/rerank_eval.py md_1024 --reranker qwen --instruction filing --depth 50     # extends the cache to 50 chunks
uv run python scripts/rerank_eval.py md_1024 --reranker qwen4b --instruction filing --depth 30 --sample 40 --seed 0   # 4B check
uv run python scripts/compare_rerankers.py md_1024                    # the rerankers compared question by question
uv run python scripts/add_sparse.py md_1024 hy_md_1024                 # add keyword vectors to a copy
uv run python scripts/evaluate_hybrid.py                              # dense, keyword and hybrid compared
uv run python scripts/candidate_pool.py                               # how often a candidate pool holds the evidence
uv run python scripts/scale_vectors.py md_1024 100000                 # phase 4: real plus synthetic vectors (also 200000 for 4e)
uv run python scripts/hnsw_grid.py artifacts/scale/md_1024_100000_vectors.npy        # 4a: the m and ef_construct grid
uv run python scripts/quant_experiment.py artifacts/scale/md_1024_100000_vectors.npy # 4b: compression
uv run python scripts/retrieval_quality_experiment.py                 # 4c: retrieval scores with an approximate index
uv run python scripts/alias_swap_experiment.py                        # 4d: alias switch under load
uv run python scripts/upsert_experiment.py --quant none               # 4e: recall after heavy upserts
kind create cluster --config deploy/k8s/kind-config.yaml              # phase 5: the local cluster
helm install qdrant qdrant/qdrant -f deploy/k8s/values.yaml           # the Qdrant cluster (after helm repo add qdrant https://qdrant.github.io/qdrant-helm)
kubectl port-forward svc/qdrant 16333:6333 16334:6334                 # leave running; the scripts below use it
kubectl apply -f deploy/k8s/loadgen.yaml && uv run python scripts/loadtest_queries.py   # load generator pod and its queries
uv run python scripts/cluster_loadtest.py                             # 5a to 5c: load each layout, check it, load test it
```
