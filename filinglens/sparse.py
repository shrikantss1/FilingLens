"""Keyword (BM25) vectors for hybrid search.

Each chunk becomes a sparse vector: one number per distinct word or figure it
contains. Qdrant multiplies a chunk's number by the word's rarity (IDF) when
the collection's sparse vector is configured with the IDF modifier, which gives
BM25 scores. A query is a sparse vector with weight 1 for each of its words.
"""
import re
import zlib
from collections import Counter, defaultdict

K1, B = 1.2, 0.75  # standard BM25 settings

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what which who with".split()
)
# words, or figures like 1,577 and 5,363.2
TOKEN = re.compile(r"[a-z]+|\d[\d,.]*\d|\d")


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def term_id(token):
    """A stable number for a word. Collisions are possible but rare and harmless."""
    return zlib.crc32(token.encode())


def document_vector(text, avg_len):
    """(indices, values) for a chunk: BM25 term weights, without the IDF part."""
    tokens = tokenize(text)
    weights = defaultdict(float)
    for token, tf in Counter(tokens).items():
        norm = tf + K1 * (1 - B + B * len(tokens) / avg_len)
        weights[term_id(token)] += tf * (K1 + 1) / norm
    return _as_lists(weights)


def query_vector(text):
    """(indices, values) for a question: weight 1 for each distinct word."""
    return _as_lists({term_id(t): 1.0 for t in set(tokenize(text))})


def _as_lists(weights):
    items = sorted(weights.items())
    return [i for i, _ in items], [v for _, v in items]
