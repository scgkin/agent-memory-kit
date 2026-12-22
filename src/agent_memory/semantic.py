"""Optional semantic layer: provider interface + fastembed adapter.

Core stays zero-dependency. Install the extra to enable:
    pip install "agent-memory-kit[semantic]"
Default model BAAI/bge-small-zh-v1.5 (512-dim, ~90MB, MIT) runs
locally via ONNX; memories never leave the machine. First use
downloads the model once, then it works offline.
"""
from __future__ import annotations

import math
import operator
import struct
from array import array
from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    model_id: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def normalize(vec: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec] if n else list(vec)


def pack_vector(vec: Sequence[float]) -> bytes:
    """Store L2-normalized: cosine becomes a plain dot product."""
    return struct.pack(f"<{len(vec)}f", *normalize(vec))


def dot_blob(query_norm: Sequence[float], blob: bytes) -> float:
    """Dot product of normalized query with a packed normalized vector."""
    vec = array("f")
    vec.frombytes(blob)
    return sum(map(operator.mul, query_norm, vec))


def unpack_vector(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class FastEmbedProvider:
    """Local ONNX embeddings via fastembed (optional dependency)."""

    def __init__(self, model_id: str = "BAAI/bge-small-zh-v1.5",
                 cache_dir: str | None = None):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise ImportError(
                "semantic layer needs the optional extra: "
                'pip install "agent-memory-kit[semantic]"') from e
        self.model_id = model_id
        self._model = TextEmbedding(model_name=model_id,
                                    cache_dir=cache_dir)
        self.dim = len(self.embed(["维度探测"])[0])

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(x) for x in v]
                for v in self._model.embed(list(texts))]


SKETCH_DIM = 64
_PROJ = None


def _projection(dim: int):
    """Deterministic Gaussian projection matrix (seeded, stable)."""
    global _PROJ
    if _PROJ is None or len(_PROJ[0]) != dim:
        import random
        rng = random.Random(20261222)
        _PROJ = [[rng.gauss(0, 1) for _ in range(dim)]
                 for _ in range(SKETCH_DIM)]
    return _PROJ


def sketch(vec: Sequence[float]) -> list[float]:
    """64-dim sketch of a normalized vector for fast candidate scan."""
    proj = _projection(len(vec))
    return normalize([sum(map(operator.mul, row, vec)) for row in proj])
