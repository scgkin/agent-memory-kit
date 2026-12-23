"""Pure lexical scoring: tokenization, token estimate, score function.

No storage, no I/O — independently testable (SRP/DRY).
"""

from __future__ import annotations

import math
import re

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def estimate_tokens(text: str) -> int:
    """Heuristic token estimate (~4 chars/token, CJK ~1.5). Not a tokenizer."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, math.ceil(cjk / 1.5 + (len(text) - cjk) / 4))


def tokenize(text: str) -> set[str]:
    """Lexical tokens: latin words + CJK unigrams and bigrams.

    Bigrams give Chinese substring queries a chance without an external
    segmenter; this is lexical matching, not semantic understanding.
    No Unicode normalization, no simplified/traditional conversion.
    """
    tokens = {t.lower() for t in _WORD_RE.findall(text)}
    for run in _CJK_RE.findall(text):
        tokens.update(run)  # unigrams
        tokens.update(run[i:i + 2] for i in range(len(run) - 1))  # bigrams
    return tokens


def idf(doc_count: int, doc_freq: int) -> float:
    """BM25 IDF (Robertson), smoothed positive for small corpora."""
    return math.log(1 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))


def bm25_relevance(matched_idf: float, query_idf: float,
                   doc_len: int, avg_doc_len: float,
                   b: float = 0.35) -> float:
    """IDF-weighted relevance with mild length normalization.

    Token index stores sets (tf=1), so this is BM25-lite: rare terms
    outweigh common ones, long docs are mildly penalized. b is small
    because memories are short facts, not long documents. Frozen
    engineering default, not tuned on any benchmark subset.
    """
    if query_idf <= 0:
        return 0.0
    norm = 1.0 - b + b * (doc_len / avg_doc_len if avg_doc_len else 1.0)
    return min(1.0, (matched_idf / query_idf) / norm)


def score_memory(relevance: float, importance: float, age_days: float,
                 half_life_days: float,
                 weights: tuple[float, float, float]) -> tuple[float, dict]:
    """Pure scoring: explainable parts + weighted total.

    The total is a ranking heuristic, not a probability or confidence.
    """
    recency = 0.5 ** (max(0.0, age_days) / half_life_days)
    parts = {"relevance": round(relevance, 6),
             "importance": round(importance, 6),
             "recency": round(recency, 6)}
    total = (weights[0] * relevance + weights[1] * importance
             + weights[2] * recency)
    return round(total, 6), parts
