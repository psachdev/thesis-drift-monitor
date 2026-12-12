"""Turn text into embeddings with a small model that runs on your own machine.

Default model: BAAI/bge-small-en-v1.5 through the `fastembed` library. It is
about 130 MB, runs on an ordinary processor (no graphics card), and fits in the
4 GB lab server's memory. Documents never leave the machine, which keeps the
series promise from Module 1.

The model is downloaded once, on first use, into data/models/ (git-ignored).

Memory: the lab runs flows in a container capped at 2 GB. fastembed's default
batch of 256 texts, each padded to 512 tokens, needs several gigabytes for the
model's attention tables alone (256 x 12 heads x 512 x 512 numbers per layer),
so the server killed the run. Embedding 8 texts at a time keeps that part to
a few hundred megabytes. Vectors are kept as compact 4-byte numbers, not
Python lists of floats, which are about eight times larger.

Settings (environment variables, all optional):
  EMBED_MODEL    model name                 (default BAAI/bge-small-en-v1.5)
  EMBED_BATCH    texts embedded at a time   (default 8)
  EMBED_THREADS  processor threads to use   (default: let the library decide)
"""

from __future__ import annotations

import hashlib
import os
from array import array
from pathlib import Path

DEFAULT_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "models"
DEFAULT_BATCH = 8


def _env_int(name: str, default: int | None) -> int | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be 1 or more, got {value}")
    return number


class CachedEmbedder:
    """Wraps any embed function so each distinct text is embedded only once.

    The experiment searches the same chunks for every question and every
    method; without this, the chunks would be embedded hundreds of times.
    """

    def __init__(self, embed):
        self._embed = embed
        self._cache: dict[str, array] = {}
        self.calls = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def __call__(self, texts: list[str]) -> list[array]:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        if missing:
            self.calls += 1
            # Vectors arrive one at a time from a generator and are stored as
            # 4-byte numbers straight away, so no full-size copy is ever held.
            for text, vector in zip(missing, self._embed(missing)):
                self._cache[self._key(text)] = array("f", vector)
        return [self._cache[self._key(t)] for t in texts]


def local_embedder(model: str = DEFAULT_MODEL, batch_size: int | None = None,
                   threads: int | None = None) -> CachedEmbedder:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "Meaning search needs the fastembed package. Install it with:\n"
            "  pip install -r requirements-retrieval.txt\n"
            "or run with --no-meaning to use exact-word search only."
        ) from exc
    batch = batch_size or _env_int("EMBED_BATCH", DEFAULT_BATCH)
    threads = threads or _env_int("EMBED_THREADS", None)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    engine = TextEmbedding(model, cache_dir=str(MODEL_DIR), threads=threads)

    def embed(texts: list[str]):
        return engine.embed(texts, batch_size=batch)

    return CachedEmbedder(embed)
