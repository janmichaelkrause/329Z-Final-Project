"""Title embedders for similarity ranking and the embedding-greedy baseline.

- "sbert":  sentence-transformers all-MiniLM-L6-v2, runs locally (default)
- "openai": OpenAI text-embedding-3-small (needs OPENAI_API_KEY)
- "hash":   character trigram hashing, no dependencies; for tests and quick sanity checks only
"""

from __future__ import annotations

import hashlib
import pickle
import threading
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "embeddings"


class Embedder:
    name = "base"

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._dirty = False

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-normalized embeddings, one row per text. Results are cached by text."""
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = np.asarray(self._embed_batch(missing), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            with self._lock:
                self._cache.update(zip(missing, vecs))
                self._dirty = True
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 1), np.float32)

    def similarity(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        q = self.embed([query])[0]
        return self.embed(texts) @ q

    # Disk cache so repeated runs do not re-embed the same titles.
    def _cache_file(self) -> Path:
        return CACHE_DIR / f"{self.name.replace('/', '_')}.pkl"

    def load_cache(self) -> None:
        f = self._cache_file()
        if f.exists():
            with open(f, "rb") as fh:
                self._cache.update(pickle.load(fh))

    def save_cache(self) -> None:
        if not self._dirty:
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self._cache_file(), "wb") as fh:
            pickle.dump(self._cache, fh)
            self._dirty = False


class HashEmbedder(Embedder):
    name = "hash"

    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = dim

    def _embed_batch(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            s = f"  {t.lower()}  "
            for j in range(len(s) - 2):
                h = int(hashlib.md5(s[j : j + 3].encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return out


class SBertEmbedder(Embedder):
    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.name = f"sbert-{model}"
        self.model = SentenceTransformer(model)

    def _embed_batch(self, texts):
        return self.model.encode(texts, batch_size=256, show_progress_bar=False)


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-small"):
        super().__init__()
        from openai import OpenAI

        self.name = f"openai-{model}"
        self.model = model
        self.client = OpenAI()

    def _embed_batch(self, texts):
        vecs = []
        for i in range(0, len(texts), 1000):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 1000])
            vecs.extend(d.embedding for d in resp.data)
        return vecs


def get_embedder(name: str = "sbert") -> Embedder:
    if name == "hash":
        e = HashEmbedder()
    elif name == "openai" or name.startswith("openai:"):
        e = OpenAIEmbedder(*name.split(":")[1:])
    elif name == "sbert" or name.startswith("sbert:"):
        e = SBertEmbedder(*name.split(":")[1:])
    else:
        raise ValueError(f"Unknown embedder '{name}'")
    e.load_cache()
    return e
