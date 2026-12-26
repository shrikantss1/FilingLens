"""Load the embedding model on the best available device."""
import torch
from sentence_transformers import SentenceTransformer

from filinglens import config


def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(config.EMBED_MODEL, device=device)
    model.max_seq_length = 1280  # chunks go up to 1024 tokens
    return model
