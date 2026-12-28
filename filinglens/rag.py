"""Answer a question from the filings: retrieve chunks, build a context, ask an LLM.

The steps, each a separate function so each can be tested on its own:
  retrieve()       filter from the question -> dense search -> rerank -> best chunks
  build_context()  number the chunks and label each with company, form, period and page
  build_messages() the system prompt plus the context and the question
  generate()       one call to the OpenAI chat API
  answer()         all of the above, returning the answer and the sources

The OpenAI key is read from OPENAI_API_KEY (environment or the untracked .env file).
The model is OPENAI_MODEL, or DEFAULT_MODEL if that is not set.
"""
import os
from dataclasses import dataclass, field

from qdrant_client import models

from filinglens import config
from filinglens.query_filter import CURRENT_ONLY, parse_question, to_qdrant_filter

DEFAULT_COLLECTION = "md_1024"
DEFAULT_MODEL = "gpt-4o"

SYSTEM_PROMPT = """You answer questions about companies' SEC filings (10-K, 10-Q, 8-K).
Use ONLY the numbered context passages below the question. Do not use outside knowledge.
- Cite the passages you used as [1], [2] after each fact or figure.
- Give figures with their units and the period they cover, as the filing states them.
- If the passages do not contain the answer, say "The retrieved filings do not contain the answer" and say what is missing. Do not guess.
- If the passages disagree, say so and cite both.
- Tables in the context are in Markdown. Read the column headings and units (for example "in millions") before quoting a number.
Be brief: the answer first, then one or two sentences of support."""


@dataclass
class Chunk:
    number: int          # the [n] the model cites
    score: float         # reranker score (or dense score if reranking is off)
    label: str           # "3M 10-K 2018, pages 45-46"
    text: str
    source: str          # document name or accession, for the source list


@dataclass
class Retrieval:
    chunks: list = field(default_factory=list)
    note: str = ""       # what filter was applied, or why nothing was found


def env_value(name, default=None):
    from filinglens.edgar import read_env_file

    return {**read_env_file(), **os.environ}.get(name, default)


class Retriever:
    """Holds the embedding model, the Qdrant client and (optionally) the reranker, loaded once."""

    def __init__(self, collection=DEFAULT_COLLECTION, rerank=True, client=None):
        from filinglens.embed import load_model
        from filinglens.retrieve import make_client

        self.collection = collection
        self.client = client or make_client()
        if not self.client.collection_exists(collection):
            names = [c.name for c in self.client.get_collections().collections]
            raise SystemExit(f"No collection called {collection!r}. Available: {names}")
        self.live = collection.startswith("live")  # live chunks have is_current, form, item and accession
        self.embedder = load_model()
        self.reranker = None
        if rerank:
            from filinglens.rerank import InstructReranker

            self.reranker = InstructReranker()

    def retrieve(self, question, shortlist=50, top=8, use_filter=True):
        from filinglens.retrieve import search

        vector = self.embedder.encode(question, normalize_embeddings=True).tolist()
        query_filter, note, spec = None, "no filter", None
        if use_filter:
            spec = parse_question(question)
            query_filter = to_qdrant_filter(spec, current_only=self.live)
            shown = {k: sorted(v) for k, v in spec.items() if v}
            note = f"filter {shown}" if shown else "no company, year or filing type found, so no filter"
        elif self.live:
            query_filter = models.Filter(must=[CURRENT_ONLY])
        hits = search(self.client, self.collection, vector, query_filter, limit=shortlist)
        if not hits:
            return Retrieval([], note + ": nothing in the collection matches")
        scores = [h.score for h in hits]
        if self.reranker is not None:
            scores = self.reranker.score(question, [h.payload["text"] for h in hits])
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:top]
        return Retrieval([self._chunk(n, hits[i], scores[i]) for n, i in enumerate(order, 1)], note)

    def _chunk(self, number, hit, score):
        p = hit.payload
        if self.live:
            label = f"{p['company']} {p['form']} period ending {p['period_end']}, {p.get('item') or 'no Item'}"
            source = p["accession"]
        else:
            pages = p["pages"]
            where = f"page {pages[0] + 1}" if len(pages) == 1 else f"pages {pages[0] + 1}-{pages[-1] + 1}"
            label = f"{p['company']} {p['doc_type']} {p['doc_period']}, {where}"
            source = p["doc_name"]
        return Chunk(number, float(score), label, p["text"], source)


def build_context(chunks):
    """The passages as the model will read them: [n] label, then the text."""
    return "\n\n".join(f"[{c.number}] {c.label}\n{c.text.strip()}" for c in chunks)


def build_messages(question, chunks):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"},
    ]


def make_llm_client():
    from openai import OpenAI

    key = env_value("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set. Add a line OPENAI_API_KEY=... to the untracked .env file "
                         "(or export it), then run again.")
    return OpenAI(api_key=key)


def generate(llm, messages, model=None):
    """One chat call. Returns (answer text, token usage as a dict)."""
    response = llm.chat.completions.create(model=model or env_value("OPENAI_MODEL", DEFAULT_MODEL),
                                           messages=messages)
    usage = response.usage
    return (response.choices[0].message.content,
            {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens})


@dataclass
class Answer:
    text: str
    retrieval: Retrieval
    model: str
    usage: dict


def answer(retriever, llm, question, model=None, shortlist=50, top=8, use_filter=True):
    """Retrieve, then ask the model. If nothing is retrieved the model is not called."""
    model = model or env_value("OPENAI_MODEL", DEFAULT_MODEL)
    retrieval = retriever.retrieve(question, shortlist=shortlist, top=top, use_filter=use_filter)
    if not retrieval.chunks:
        return Answer("No passages were found for this question, so no answer was generated.",
                      retrieval, model, {})
    text, usage = generate(llm, build_messages(question, retrieval.chunks), model)
    return Answer(text, retrieval, model, usage)
