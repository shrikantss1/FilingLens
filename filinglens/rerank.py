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


# --- Instruction-aware reranker (Qwen3-Reranker): a language model asked "does this passage meet the
# --- requirement in the instruction?", scored by the probability it answers "yes".

_SYSTEM = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
           "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
_ANSWER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
FILING_INSTRUCTION = ("Given a question about a company's SEC filing, find the passage that contains the figures "
                      "or facts needed to answer it, such as the relevant financial statement lines")


def format_pair(instruction, question, text):
    """The text the model reads for one (question, chunk) pair."""
    return f"<Instruct>: {instruction}\n<Query>: {question}\n<Document>: {text}"


class InstructReranker:
    def __init__(self, model_name=None, max_length=2048, dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = model_name or config.INSTRUCT_RERANK_MODEL
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        self.head = self.tokenizer.encode(_SYSTEM, add_special_tokens=False)
        self.tail = self.tokenizer.encode(_ANSWER, add_special_tokens=False)
        self.max_length = max_length

    @torch.no_grad()
    def score(self, question, texts, instruction=FILING_INSTRUCTION, batch_size=4):
        """Probability of "yes" for each text, in the order given. Higher is a better match."""
        room = self.max_length - len(self.head) - len(self.tail)
        pairs = [format_pair(instruction, question, t) for t in texts]
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i]))  # similar lengths per batch
        scores = [0.0] * len(pairs)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = self.tokenizer([pairs[i] for i in idx], padding=False, truncation="longest_first",
                                 return_attention_mask=False, max_length=room)
            enc["input_ids"] = [self.head + ids + self.tail for ids in enc["input_ids"]]
            batch = self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
            hidden = self.model.model(**batch).last_hidden_state[:, -1, :]  # left padding: last = real token
            logits = self.model.lm_head(hidden)
            pair_logits = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1)
            yes = torch.log_softmax(pair_logits.float(), dim=1)[:, 1].exp().tolist()
            for i, value in zip(idx, yes):
                scores[i] = value
        return scores
