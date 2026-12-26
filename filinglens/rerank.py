"""Reranking with a cross-encoder.

The dense search compares the question's vector with each chunk's vector. A
cross-encoder reads the question and one chunk together and scores how well
the chunk answers it. It is slower, so it only re-orders a shortlist.
"""
import torch
from sentence_transformers import CrossEncoder

from filinglens import config


def load_reranker(max_length=1280):
    """Load the reranker. Inputs longer than max_length tokens (question plus chunk) are cut."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Raw scores, not squashed to 0..1, so strong matches don't tie at 1.0.
    return CrossEncoder(config.RERANK_MODEL, device=device, max_length=max_length,
                        activation_fn=torch.nn.Identity())


def score_pairs(model, question, texts, batch_size=8):
    """One relevance score per text; higher means a better answer to the question."""
    pairs = [(question, text) for text in texts]
    return model.predict(pairs, batch_size=batch_size, show_progress_bar=False).tolist()


def reorder(scores):
    """Positions sorted by score, best first. Equal scores keep their original order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
