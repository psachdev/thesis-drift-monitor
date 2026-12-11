"""Turn text into embeddings with a small model that runs on your own machine.

Default model: BAAI/bge-small-en-v1.5 through the `fastembed` library. It is
about 130 MB, runs on an ordinary processor (no graphics card), and fits in the
4 GB lab server's memory. Documents never leave the machine, which keeps the
series promise from Module 1.

The model is downloaded once, on first use, into data/models/ (git-ignored).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

DEFAULT_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "models"


class CachedEmbedder:
    """Wraps any embed function so each distinct text is embedded only once.

    The experiment searches the same chunks for every question and every
    method; without this, the chunks would be embedded hundreds of times.
    """

    def __init__(self, embed):
        self._embed = embed
        self._cache: dict[str, list[float]] = {}
        self.calls = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        if missing:
            self.calls += 1
            for text, vector in zip(missing, self._embed(missing)):
                self._cache[self._key(text)] = list(vector)
        return [self._cache[self._key(t)] for t in texts]


def local_embedder(model: str = DEFAULT_MODEL) -> CachedEmbedder:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "Meaning search needs the fastembed package. Install it with:\n"
            "  pip install -r requirements-retrieval.txt\n"
            "or run with --no-meaning to use exact-word search only."
        ) from exc
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    engine = TextEmbedding(model, cache_dir=str(MODEL_DIR))
    return CachedEmbedder(lambda texts: [list(map(float, v)) for v in engine.embed(texts)])
