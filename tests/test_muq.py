"""muq.py with a fake model (no download needed)."""
import numpy as np
import torch

from aimv.audio.muq import MuQScorer


def test_text_is_embedded_one_by_one_and_cached():
    calls = []

    def model(texts):
        calls.append(texts)
        return torch.tensor([[float(len(texts[0])), 0.0]])

    scorer = MuQScorer.__new__(MuQScorer)  # skip __init__, it loads the model
    scorer.model, scorer._text_cache = model, {}
    emb = scorer.embed_text(["piano", "rock", "piano"])
    assert emb.shape == (3, 2) and np.allclose(np.linalg.norm(emb, axis=1), 1)
    scorer.embed_text(["rock"])
    assert calls == [["piano"], ["rock"]]  # no batches, no repeats
