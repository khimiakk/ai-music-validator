"""audio and text embeddings with MuQ-MuLan."""
from __future__ import annotations

import numpy as np

from .clap import l2norm

DEFAULT_MODEL = "OpenMuQ/MuQ-MuLan-large"


class MuQScorer:
    """same interface as ClapScorer, but 24 kHz audio."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from muq import MuQMuLan

        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = MuQMuLan.from_pretrained(model_name).to(self.device).eval()
        # muq 0.1.0 expects transformers 4, two fixes for version 5
        conformer = self.model.mulan_module.audio.model.model.conformer
        conformer.config._attn_implementation = "eager"
        conformer.register_forward_hook(lambda module, args, out: {**out, "hidden_states": (out["last_hidden_state"],)})
        self.model_name = model_name
        self.sr = self.model.sr
        self.logit_scale = float(self.model.mulan_module.contrast.temperatures.exp().item())
        self._text_cache: dict[str, np.ndarray] = {}

    def embed_audio(self, windows: list[np.ndarray]) -> np.ndarray:
        import torch

        with torch.no_grad():
            emb = self.model(wavs=torch.from_numpy(np.stack(windows)).to(self.device))
        return l2norm(emb.cpu().float().numpy())

    def embed_text(self, texts: list[str]) -> np.ndarray:
        import torch

        for t in dict.fromkeys(texts):
            if t not in self._text_cache:
                with torch.no_grad():  # one by one: padding changes the embedding
                    emb = self.model(texts=[t])
                self._text_cache[t] = l2norm(emb.cpu().float().numpy())[0]
        return np.stack([self._text_cache[t] for t in texts])
