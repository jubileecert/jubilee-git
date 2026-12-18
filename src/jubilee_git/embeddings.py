"""Deterministic zero-GPU char-ngram dense fallback and optional SentenceTransformers adapter.

Zero `assert` statements (`python -O -B` safe). Pure stdlib + NumPy by default.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Callable, Optional, Tuple

import numpy as np

from jubilee_ai.hybrid_memory import _normalize_bm25_text

DEFAULT_EMBEDDING_DIM: int = 256


def char_ngram_embedding(
    text: str,
    *,
    dim: int = DEFAULT_EMBEDDING_DIM,
    n_range: Tuple[int, int] = (3, 5),
) -> np.ndarray:
    """Compute a 100% deterministic, zero-GPU unit float64 char n-gram hashed embedding.

    Applies Jubilee's Unicode NFKD + homoglyph/invisible-filler normalizer before hashing
    character n-grams with BLAKE2b signed feature hashing so results are bit-identical
    across Python runs, OSes, and CPUs.
    """
    dim_i = int(dim)
    if dim_i <= 0:
        raise ValueError(f"dim must be > 0 (got {dim!r}).")
    n_lo, n_hi = int(n_range[0]), int(n_range[1])
    if n_lo <= 0 or n_hi < n_lo:
        raise ValueError(f"Invalid n_range {n_range!r}.")

    norm = " ".join(_normalize_bm25_text(str(text)).lower().split())
    if not norm:
        raise ValueError("Cannot compute char_ngram_embedding for empty text.")

    padded = f" {norm} "
    vec = np.zeros(dim_i, dtype=np.float64)
    tokens_hashed = 0
    for n in range(n_lo, n_hi + 1):
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            gram = padded[i : i + n].encode("utf-8")
            digest = hashlib.blake2b(gram, digest_size=8, person=b"JitNgramV1").digest()
            val = struct.unpack("<Q", digest)[0]
            bucket = int(val % dim_i)
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign
            tokens_hashed += 1

    if tokens_hashed == 0:
        digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=8, person=b"JitNgramV1").digest()
        val = struct.unpack("<Q", digest)[0]
        vec[int(val % dim_i)] = 1.0

    nrm = float(np.linalg.norm(vec))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        vec[0] = 1.0
        return vec
    return vec / nrm


def load_sentence_transformer_embedder(
    model_name: str = "BAAI/bge-m3",
    *,
    device: Optional[str] = None,
) -> Callable[[str], np.ndarray]:
    """Load an optional dense embedding callable via `sentence-transformers` (`jubilee-git[embeddings]`)."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional dense embeddings require `sentence-transformers`. "
            "Install with: pip install jubilee-git[embeddings]"
        ) from exc

    kwargs = {}
    if device is not None:
        kwargs["device"] = str(device)
    model = SentenceTransformer(str(model_name), **kwargs)

    def _encode(text: str) -> np.ndarray:
        arr = model.encode(str(text), normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(arr, dtype=np.float64).reshape(-1)

    return _encode


__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "char_ngram_embedding",
    "load_sentence_transformer_embedder",
]
