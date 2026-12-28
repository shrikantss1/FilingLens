"""Answer a question about the filings with an LLM, using retrieved chunks as the context.

usage (from the repo root):
  rag.py                          interactive: type a question, get an answer, repeat
  rag.py "question text"          one question
options:
  --collection NAME   which collection to search          (default: md_1024)
  --top N             how many chunks go to the model      (default: 8)
  --shortlist N       how many the dense search hands to the reranker (default: 50)
  --model NAME        the OpenAI model (default: OPENAI_MODEL in .env, else gpt-4o)
  --no-filter         skip the company/year/type filter read from the question
  --no-rerank         skip the reranker (faster start, lower recall)
  --show-context      print the exact context sent to the model
  --dry-run           retrieve and print the prompt, but do not call the model (no key needed, no cost)

Needs Qdrant running (docker compose up -d) and OPENAI_API_KEY in the untracked .env file.
"""
import argparse

from filinglens import rag

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--collection", default=rag.DEFAULT_COLLECTION)
ap.add_argument("--top", type=int, default=8)
ap.add_argument("--shortlist", type=int, default=50)
ap.add_argument("--model")
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--no-rerank", action="store_true")
ap.add_argument("--show-context", action="store_true")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

retriever = rag.Retriever(args.collection, rerank=not args.no_rerank)
llm = None if args.dry_run else rag.make_llm_client()


def run(question):
    retrieval = retriever.retrieve(question, shortlist=args.shortlist, top=args.top,
                                   use_filter=not args.no_filter)
    print(f"\n{retrieval.note}")
    if not retrieval.chunks:
        print("No passages found, so no model call. Try --no-filter, or check which filings are loaded.")
        return
    if args.show_context or args.dry_run:
        print("\n--- context sent to the model ---\n" + rag.build_context(retrieval.chunks) + "\n---")
    if args.dry_run:
        return
    text, usage = rag.generate(llm, rag.build_messages(question, retrieval.chunks), args.model)
    print(f"\n{text}\n")
    print("Sources:")
    for c in retrieval.chunks:
        print(f"  [{c.number}] {c.label}   ({c.source}, score {c.score:.3f})")
    print(f"\ntokens: {usage['prompt']} in, {usage['completion']} out")


if args.question:
    run(args.question)
else:
    print(f"collection {args.collection}. Type a question (empty line to quit).")
    while True:
        try:
            question = input("\nquestion> ").strip()
        except EOFError:
            break
        if not question:
            break
        run(question)
