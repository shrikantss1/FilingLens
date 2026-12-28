# FilingLens

Question answering over company annual and quarterly reports (SEC filings), with citations to the filing, section and page.

Example: "What was 3M's capital expenditure in FY2018?"

## Goals

- Retrieval from large PDF and HTML documents with tables
- Measure Recall@k, Precision@k and MRR
- Tune approximate nearest neighbor (ANN) search with HNSW parameters
- Deploy on a scalable vector database
- Keep the index updated as new filings arrive
- Build and benchmark on Qdrant (a repeat on Milvus was planned and then skipped by decision)

## Status

Phase 1 (baseline) is done. Phase 2 (retrieval quality) is in progress: the metadata filter, the table format and chunk size tests and the reranker tests are done. Phase 3 (SEC EDGAR live feed) is built. Phase 4 (Qdrant tuning) is done: the HNSW sweep, compression, alias switch and upsert experiments were run on up to 200,000 vectors (mostly synthetic, see below). Testing at 1,000,000 vectors was skipped by decision. Phase 5 (Qdrant on Kubernetes) is done: the cluster, three sharding layouts and the load test; failure and upgrade tests were skipped by decision. Phase 6 (frequent updates) is in progress: a Kafka queue, workers and an EDGAR feed watcher are built and passed a crash test; the burst and stability runs were not completed.

Scores on all 150 questions, exact search, top 20 results. Full tables, question types and caveats are in [EVALUATION.md](EVALUATION.md).

| Setup | MRR | Recall@10 | Recall@20 |
|---|---|---|---|
| Baseline chunks, dense search, whole collection (42,324 chunks) | 0.246 | 0.413 | 0.484 |
| Baseline chunks, with the company, year and filing type filter | 0.320 | 0.524 | 0.663 |
| Markdown tables, 512 tokens, with filter (`md_512`) | 0.310 | 0.532 | 0.671 |
| Markdown tables, 1024 tokens, with filter (`md_1024`) | 0.312 | 0.578 | 0.724 |
| `md_1024` with filter, then reranker over the top 20 | 0.378 | 0.602 | 0.724 |
| `md_1024` with filter, then Qwen3-Reranker-0.6B over the top 30 (filing instruction) | 0.492 | 0.738 | 0.784 |
| `md_1024` with filter, then Qwen3-Reranker-0.6B over the top 50 (filing instruction) | 0.496 | 0.777 | 0.837 |
| Baseline chunks, searching only the evidence filing (upper bound for filtering) | 0.355 | 0.564 | 0.723 |

What this shows so far:

- The metadata filter helps the most. Its rules were written after reading these 150 questions, so the filtered scores may be optimistic.
- Markdown tables at 1024 tokens improve recall at depth (Recall@10 and @20) but not ranking (MRR, Recall@1). Part of that gain may come from retrieving more text per result.
- Hybrid search (dense plus BM25 keyword vectors) did not help: MRR 0.293 against 0.312 for dense alone, with the filter.
- A cross-encoder reranker over the top 20 to 30 results raises MRR from 0.312 to about 0.38 on `md_1024` with the filter. It improves ranking, not recall: pages missing from the dense top 20 stay missing. Reranking more than about 30 chunks does not help (top 100: MRR 0.369) and takes 11 seconds per question on this Mac. That reranker uses less than half of what a perfect one could reach. An instruction-aware reranker (Qwen3-Reranker-0.6B) does much better: over the top 30, MRR 0.492 and Recall@5 0.631, at about 6 seconds per question here. Over the top 50 it reaches Recall@5 0.666 at about 11 seconds per question. Both miss the 0.8 Recall@5 target. A 4B Qwen reranker ranks better again on a 44-question check (MRR 0.670 against 0.564 over the top 30) but takes about 41 seconds per question here and adds almost nothing to Recall@5.

Not loaded: 276 of the 360 filings, including all of Apple, eBay, FedEx, Intel, McDonalds, Oracle, PG&E and Salesforce. Loading the full corpus is a separate planned step, scored on its own.

Try it: `uv run python scripts/ask.py "What is the FY2018 capital expenditure for 3M?" --collection md_1024`. Run `uv run pytest` for the tests. Code is in `filinglens/` (package), `scripts/` (parse, load, evaluate, analyse, ask) and `tests/`.

## Architecture

Two paths share one store. The **ingest path** turns filings into chunks and vectors. The **query path** finds the best chunks for a question.

```mermaid
flowchart TB
    subgraph SRC[Sources]
        FB[FinanceBench PDFs<br/>84 filings, 150 questions]
        ED[SEC EDGAR<br/>all-filers feed and filing HTML]
    end

    subgraph ING[Ingest path]
        FW[Feed watcher<br/>feed_watcher.py]
        KQ[(Kafka<br/>filings.discovered<br/>keyed by CIK)]
        WK[Ingest workers<br/>ingest_worker.py, any number]
        REG[(Filing registry<br/>SQLite)]
        PARSE[Parse<br/>Docling for PDF,<br/>html_parse.py for HTML]
        CH[Chunk<br/>HybridChunker, Markdown tables,<br/>1,024 tokens]
        EMB[Embed<br/>BGE-M3 dense, 1,024-d]
    end

    subgraph STORE[Qdrant: Docker or Kubernetes]
        MD[(md_1024<br/>dataset filings)]
        LV[(live<br/>new filings,<br/>is_current flag)]
    end

    subgraph QRY[Query path]
        Q[Question]
        QF[Metadata filter<br/>company, year, form type<br/>from the question text]
        DS[Dense search<br/>top 30 to 50]
        RR[Rerank<br/>Qwen3-Reranker-0.6B]
        CTX[Build context<br/>numbered chunks with<br/>company, form, year, page]
        LLM[OpenAI chat model<br/>answers only from the context]
        OUT[Answer with citations<br/>chunk numbers and a source list]
    end

    FB --> PARSE
    ED --> FW
    FW -->|new filing| KQ
    KQ --> WK
    WK <--> REG
    WK --> PARSE
    PARSE --> CH --> EMB
    EMB --> MD
    EMB --> LV

    Q --> QF --> DS --> RR --> CTX --> LLM --> OUT
    MD --> DS
    LV --> DS
```

What is built and what is not:

- Retrieval (filter, dense search, rerank) is scored on the 150 questions (`scripts/evaluate.py`). Generation (`scripts/rag.py`, `filinglens/rag.py`) sends the top chunks to an OpenAI model and prints the answer with its sources. It needs `OPENAI_API_KEY` in `.env`. The generated answers have not been scored against the reference answers.
- The dataset collection `md_1024` is loaded from the PDFs by the phase 1 and 2 scripts, not through Kafka. Kafka and the workers feed `live`.
- A worker commits a Kafka message only after the filing is done. A crash makes the message come again, and processing it twice is harmless because chunk IDs come from the content.
- Searching `md_1024` and `live` in one question (cross-collection search) is not built, so the query path reads one collection at a time.
- Qdrant runs as one Docker container locally, or as a three-pod cluster on Kubernetes (phase 5). Milvus was skipped.

## Data

| Path | Contents |
|---|---|
| `pdfs/` | 368 filing PDFs, about 53,900 pages |
| `data/financebench_document_information.jsonl` | Metadata for 360 documents (company, sector, type, period, link) |
| `data/financebench_open_source.jsonl` | 150 FinanceBench questions with answers and evidence pages, covering 84 documents |

Known points:

- `evidence_page_num` appears to count from 0 (checked on one 3M example).
- Two Intel 8-K PDFs failed to open with `pypdf`.
- Eight PDFs are not listed in the document information file.

## Stack (proposed)

| Component | Choice |
|---|---|
| Language | Python 3.12, managed with `uv` |
| PDF parsing | Docling (table-aware) |
| Embedding model | BGE-M3 (dense and sparse vectors, 1,024 dimensions), compared against at least one other model |
| Vector database | Qdrant first (Docker locally, then Kubernetes with Helm), Milvus was planned for comparison and skipped by decision |
| Ingestion queue | Kafka |
| Retrieval evaluation | Own code: Recall@k, Precision@k, MRR from page labels |
| Answer evaluation (later) | Number matching with tolerance, plus DeepEval for text answers |

## Plan

Everything is built and benchmarked on Qdrant. Phases 7 and 8 (Milvus and the comparison) were planned and then skipped by decision, so the project stops after phase 6.

| Phase | What to build | Done when |
|---|---|---|
| 1. Baseline | Parse the 84 evaluation documents, chunk, embed, store in Qdrant | First Recall@k, Precision@k and MRR numbers |
| 2. Retrieval quality | Table-aware chunking, hybrid search, metadata filters, reranker | Each change is compared against the baseline |
| 3. SEC EDGAR: the live feed | EDGAR client, HTML parser, filing registry and a watcher for new filings (no large backfill) | New filings are detected, parsed and ingested |
| 4. Qdrant tuning | HNSW sweep, quantization, collection alias swap | Recall vs. latency, memory and build time plots, and the recall lost to quantization |
| 5. Qdrant on Kubernetes | Helm deployment, sharding, load test | Throughput limit is known |
| 6. Frequent updates | Kafka workers, amendments, freshness tracking | New filings become searchable within a target time |
| 7. Milvus (skipped by decision) | Same data, same vectors, same tests, same Kubernetes setup | Same numbers as phases 2 to 6 |
| 8. Comparison (skipped by decision) | Qdrant and Milvus side by side | Written report |

Answer generation with citations can be added after phase 2. A query planner for multi-company and multi-year questions can be added after phase 8.

## Evaluation

- Retrieval is scored by our own code against page-level labels. It is deterministic, fast and free, which the tuning sweeps and the store comparison need.
- Measure ANN recall against exact search separately from retrieval recall against the golden set.
- Once answers are generated, compare numbers with a tolerance (for example, 1,577 against $1,577 million), and use DeepEval for text answers. Keep these checks in CI.
- Ragas may help draft extra questions, but generated questions need their evidence pages labelled by hand.

### Fair comparison rules for phase 7 (not used: phases 7 and 8 were skipped)

- **Same vectors:** embed once, save the dense and sparse vectors to disk, and load the same files into both stores.
- **Same hybrid fusion:** use the same method in both (for example, reciprocal rank fusion).
- **Same resources:** the same CPU and memory limits on the same cluster.
- **Matched recall:** compare latency at equal ANN recall against exact search.
- **Same filters and compression:** index the same fields and use the same quantization level.
- With 150 questions and matched ANN recall, retrieval scores should be nearly identical. Expect the differences in latency, throughput, memory, build time and operating effort.
- Docker on this Mac has about 8 GB of memory. Milvus runs several components, so raise the limit or use its single-node mode.

## Phase details

### Phase 1: Baseline

- Put metadata on every chunk: ticker, form type, fiscal period, section, page.
- Label relevance at page level, so labels stay valid when chunking changes.
- Scores on 84 documents will look better than on the full corpus, because there are fewer distractors.

### Phase 2: Retrieval quality

- Split chunks along Item and section boundaries.
- Keep tables whole, normalize numbers and store units (for example, "in millions").
- Embed a short LLM summary of each table alongside the table.
- Compare dense, BM25, hybrid, and hybrid with a reranker.
- Index metadata (company, filing type, period) and compare filtered and unfiltered search.
- Tag questions by type: text, single-table lookup, calculation across tables, comparison across years.
- Grow the evaluation set from 150 to 300 or more questions. Treat small score differences on 150 as noise.

### Phase 3: SEC EDGAR

A large historical backfill was dropped: it takes too long on one Mac (days for the full S&P 500). Phase 3 covers new filings only.

- **3a, done:** an EDGAR client (`filinglens/edgar.py`) that follows the access rules: at most 10 requests per second (it uses 5), a contact in the `User-Agent` header read from the untracked `.env` file, and a local cache. `scripts/edgar_check.py` matched a dataset filing to EDGAR by accession number and confirmed the HTML holds the same figures.
- **3b, done:** an HTML parser (`filinglens/html_parse.py`) that turns EDGAR's bold-text headings into real headings (PART, Item, notes, statement titles), removes running page headers, merges `$` and `%` cells and drops empty table columns. Each chunk gets its Item. HTML has no pages, so citations use the filing and section. See `EVALUATION.md` for how well it works on five companies.
- **3c, done:** a filing registry (`filinglens/registry.py`, SQLite in the git-ignored `state/` folder) with one row per filing, keyed by accession number: status, attempts, errors, EDGAR's acceptance time (for freshness lag later) and a link from each amendment to its original. A watchlist of the dataset's 40 companies with their EDGAR CIKs is in `config/watchlist.csv` (38 are active filers). `scripts/discover_filings.py` finds new 10-K, 10-Q and amendment filings and records them; a second run adds nothing. No PDF matching is needed, because the live feed only brings filings newer than the dataset's.
- **3e, done:** `scripts/live_feed.py` finds new filings of the watched companies (it asks EDGAR for each company's recent filings), records them, then downloads, parses, chunks and embeds each pending filing into a separate `live` collection. Run `uv run python scripts/live_feed.py --interval 600` to repeat every 10 minutes, or without `--interval` for one cycle. A later amendment hides the older chunks for the Items it contains (a flag, `is_current`, not a deletion), and `ask.py --collection live` searches current chunks only. `doc_period` is the filing's fiscal year, as in the dataset. It has been run once over 7 filings, not yet as a continuous service. The queue and workers, and EDGAR's all-filers feed, come in phase 6.
- **Compute:** a typical filing is about 300 chunks, so about 30 seconds of embedding on this Mac (an estimate). Earnings season sends thousands of filings in a day, which is what phase 6 is for.

### Phase 4: Qdrant tuning

- Sweep `m`, `ef_construct` and `hnsw_ef`. Report ANN recall against exact search, p95 latency, memory and build time.
- Test quantization and report the recall it costs.
- Switch embedding models without downtime using a collection alias swap.

Results so far (details and caveats in `EVALUATION.md`):

- **HNSW settings barely matter at 100,000 vectors.** ANN recall@10 is 0.98 to 0.99 from search effort 128 up for all nine `m` and `ef_construct` combinations; index builds take 6 to 14 seconds. Searches with the metadata filter are essentially exact (0.997 to 1.000).
- **Compression:** scalar with re-scoring keeps recall (0.985 to 0.988 against 0.987) at a quarter of the memory for searching; binary with re-scoring on 4 times the candidates keeps 0.975 at one thirty-second. Never use binary without re-scoring. Product quantization is slow to build and no better than binary.
- **An approximate index does not change retrieval scores** on the 150 real questions (HNSW effort 64 or more, scalar, product, or binary with re-scoring): the same MRR and Recall@k, question by question.
- **The alias switch works under load:** 1,201 searches across two switches, none failed.
- **Recall holds after adding 100,000 vectors** to an index of 100,000 (0.988 to 0.990).

### Phase 5: Qdrant on Kubernetes

Status: a local `kind` cluster (`deploy/k8s/kind-config.yaml`) runs three Qdrant pods from the official Helm chart (`deploy/k8s/values.yaml`). Three layouts of a 200,000-vector test set (mostly synthetic) were loaded, checked against a direct calculation, and load tested from a pod inside the cluster. Details and caveats are in `EVALUATION.md`.

- A pod needs well over the size of its vectors in memory: at 1.5 GiB, one pod holding 0.82 GB of vectors thrashed (59 to 108 searches per second); at 3 GiB it served about 2,400.
- At this data size one shard on one pod was the fastest layout that searches everything (about 2,400 searches per second, p95 under 5 ms at 8 clients). Automatic sharding over 6 shards peaked at 1,631 per second with filters, because each search goes to every shard.
- Sharding by company was the most efficient when a search named its company (4,178 per second, p95 32 ms, with unexplained dips at two load levels) and by far the slowest when it could not (5 to 15 per second with no filter).
- Not done: killing a pod and a rolling upgrade under load (skipped by decision); memory per layout under load; repeating the company-routed run.


- Deploy with the official Helm chart, with fixed resource limits.
- Shard by ticker or year, and index the filtered fields (ticker, period, form type).
- Load-test to find where latency stops meeting the target.
- Raw 1,024-dimension float vectors take about 20 GB at 5 million chunks, before the HNSW index.

### Phase 6: Frequent updates

Status: the watcher (`scripts/feed_watcher.py`) polls EDGAR's all-filers feed and puts new filings of the watched companies on a Kafka queue (`docker compose up -d kafka`); workers (`scripts/ingest_worker.py`, any number) ingest them. A crash test (2 workers, one killed mid-filing, 8 filings) lost and duplicated nothing. `scripts/burst_test.py` and `scripts/overnight_phase6.py` measure throughput and stability, but the long run was stopped soon after it began for lack of memory on this laptop, so there are no scaling or freshness results yet. Cross-collection search and the embedding-model switch are not built. Details in `EVALUATION.md`.

- Workers parse, chunk and embed queued filings, then upsert using content-hash IDs.
- Treat an amended filing (10-K/A) as an update to the original. Replace only the parts it restates, since many amendments are partial.
- Check ANN recall after heavy upserts.
- Track freshness lag from filing time to searchable time.

### Phase 7: Milvus (skipped by decision)

- Deploy with its Helm chart under the same resource limits as phase 5.
- Load the saved vectors, then repeat the phase 2 to 6 tests with the same settings.

### Phase 8: Comparison (skipped by decision)

- Tables and plots for retrieval scores, ANN recall, latency at matched recall, throughput, memory, build time, update behavior and operating effort.
- A short recommendation for when to use each store.
