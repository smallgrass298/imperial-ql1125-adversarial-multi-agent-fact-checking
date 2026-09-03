"""Optional frozen-Llama semantic embeddings with train-only PCA projection."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.decomposition import PCA

from .features import context_key


def encode_context(model, tokenizer, text, max_length=768):
    """Mean-pool only the final backbone layer; no generation or gold inputs."""
    import torch

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    backbone = getattr(model, "model", None)
    if backbone is None:
        get_base_model = getattr(model, "get_base_model", None)
        backbone = get_base_model() if get_base_model else model
    with torch.no_grad():
        output = backbone(
            **encoded,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        )
    hidden = output.last_hidden_state[0].float()
    mask = encoded["attention_mask"][0].float().unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=0) / mask.sum().clamp_min(1.0)
    result = pooled.cpu().numpy().astype(np.float32)
    del output, hidden, pooled, encoded
    return result


class EmbeddingProjector:
    def __init__(self, dimensions=128, random_state=0):
        self.dimensions = int(dimensions)
        self.pca = PCA(
            n_components=self.dimensions,
            whiten=True,
            random_state=random_state,
        )

    def fit(self, vectors):
        self.pca.fit(np.asarray(vectors, dtype=np.float32))
        return self

    def transform(self, vector):
        return self.pca.transform(
            np.asarray(vector, dtype=np.float32).reshape(1, -1)
        )[0].astype(np.float32)

    def save(self, path):
        joblib.dump(self, path)


def save_cache(path, contexts, projected_vectors):
    joblib.dump(
        {
            context_key(context): np.asarray(vector, dtype=np.float32)
            for context, vector in zip(contexts, projected_vectors)
        },
        path,
    )
