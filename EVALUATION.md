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

## Limits of these results

- 150 questions is a small set. Differences of a few points are within noise, and no significance tests were run.
- A hit is a page match, not an answer check. Chunks spanning two pages count both pages.
- The question types are not independent samples of real use. FinanceBench questions often name the company and year, which the filter relies on.
- A figure that appears on a page other than the labelled one still counts as a miss.
- All scores use exact search. Approximate (HNSW) search has not been evaluated yet.

## Not yet measured

Hybrid and keyword search, a reranker, cleaning of question wording, further table-aware chunking (titles, units in each row, dot leaders), content-based scoring, HNSW tuning, quantization, deployment and update tests, and the Milvus comparison.

## Reproducing

```sh
uv sync && docker compose up -d
uv run python scripts/parse_docs.py                                   # parse 84 PDFs
uv run python scripts/load_all.py                                     # baseline collection
uv run python scripts/load_all.py --collection md_512  --table-format markdown --max-tokens 512
uv run python scripts/load_all.py --collection md_1024 --table-format markdown --max-tokens 1024
uv run python scripts/evaluate.py baseline                            # writes artifacts/results/<collection>.json
uv run python scripts/analyze_misses.py                               # why questions missed
```
