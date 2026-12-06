from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from .external_budget import BudgetRecord


DEFAULT_SCORE_SCALE = 1.0
DEFAULT_SCORE_OFFSET = 0.09
DEFAULT_SEMANTIC_WEIGHT = 0.70
DEFAULT_LEXICAL_WEIGHT = 0.20
DEFAULT_ENTITY_WEIGHT = 0.10

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAPITALIZED_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?)\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|sept|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "with",
    "you",
    "your",
}


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(hi, max(lo, float(value)))


def _memory_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("memory_id") or "")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_historical(old: BudgetRecord, new: BudgetRecord) -> bool:
    return (old.created_at_index, old.result_index, old.memory_id) < (
        new.created_at_index,
        new.result_index,
        new.memory_id,
    )


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or scores.size == 0:
        return np.asarray([], dtype=np.int64)
    k = min(k, int(scores.size))
    if k == scores.size:
        return np.argsort(-scores, kind="stable")
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.lexsort((idx, -scores[idx]))]


def _lexical_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(str(text).lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _entity_tokens(text: str, metadata: dict[str, Any] | None = None) -> set[str]:
    raw = str(text)
    tokens: set[str] = set()
    tokens.update(f"date:{m.group(0).lower()}" for m in _DATE_RE.finditer(raw))
    tokens.update(f"num:{m.group(0).lower()}" for m in _NUMBER_RE.finditer(raw))
    tokens.update(f"month:{m.group(0).lower()}" for m in _MONTH_RE.finditer(raw))
    for match in _CAPITALIZED_RE.finditer(raw):
        phrase = re.sub(r"\s+", "_", match.group(0).strip().lower())
        if phrase and phrase not in _STOPWORDS:
            tokens.add(f"cap:{phrase}")
    meta = metadata if isinstance(metadata, dict) else {}
    for key in (
        "speaker",
        "speaker_name",
        "role",
        "turn_id",
        "source_turn_id",
        "evidence_id",
        "session_id",
    ):
        value = meta.get(key)
        if value not in {"", None}:
            tokens.add(f"{key}:{str(value).strip().lower()}")
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _entity_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def embed_records(memory: Any, records: list[BudgetRecord]) -> tuple[np.ndarray, float, str]:
    """Batch embed memory texts and return L2-normalized vectors."""

    texts = [r.memory_text for r in records]
    t0 = now_ms()
    embedder = getattr(memory, "embedding_model", None)
    backend = type(embedder).__name__ if embedder is not None else "unknown"
    if not texts:
        return np.zeros((0, 0), dtype=np.float32), now_ms() - t0, backend

    st_model = getattr(embedder, "model", None)
    if st_model is not None and hasattr(st_model, "encode"):
        backend += ".SentenceTransformer.encode"
        arr = np.asarray(
            st_model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
    elif embedder is not None and hasattr(embedder, "embed_batch"):
        backend += ".embed_batch"
        arr = _normalize_rows(np.asarray(embedder.embed_batch(texts, "search"), dtype=np.float32))
    elif embedder is not None and hasattr(embedder, "embed"):
        backend += ".embed_loop"
        arr = _normalize_rows(np.asarray([embedder.embed(text, "search") for text in texts], dtype=np.float32))
    else:
        raise ValueError("Memory object does not expose an embedding_model with encode/embed_batch/embed")
    return _normalize_rows(arr), now_ms() - t0, backend


def collect_mem0_search_candidates(
    memory: Any,
    ordered: list[BudgetRecord],
    *,
    filters: dict[str, Any],
    relation_search_top_k: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Reference candidate backend: official Memory.search then causal filtering."""

    by_id = {r.memory_id: r for r in ordered}
    candidates: dict[str, list[dict[str, Any]]] = {}
    search_calls = 0
    candidate_count = 0
    t0 = now_ms()
    for rec in ordered:
        result = memory.search(
            rec.memory_text,
            top_k=relation_search_top_k,
            filters=filters,
            threshold=0.0,
            rerank=False,
        )
        search_calls += 1
        rows: list[dict[str, Any]] = []
        for raw_row in list((result or {}).get("results", []) or []):
            old_id = _memory_id(raw_row)
            old_rec = by_id.get(old_id)
            if old_rec is None or old_rec.memory_id == rec.memory_id or not _is_historical(old_rec, rec):
                continue
            row = dict(raw_row)
            row.setdefault("id", old_rec.memory_id)
            row.setdefault("memory", old_rec.memory_text)
            row.setdefault("metadata", old_rec.metadata)
            row["score"] = _safe_float(row.get("score"), 0.0)
            row["relation_candidate_backend"] = "mem0_search"
            rows.append(row)
        candidate_count += len(rows)
        candidates[rec.memory_id] = rows
    stats = {
        "relation_candidate_backend": "mem0_search",
        "future_memory_access": True,
        "future_filter": True,
        "relation_search_calls": search_calls,
        "mem0_search_calls": search_calls,
        "mem0_search_ms": now_ms() - t0,
        "candidate_count": candidate_count,
    }
    return candidates, stats


def rank_embedding_hybrid_candidates(
    new_record: BudgetRecord,
    old_records: list[BudgetRecord],
    semantic_scores: list[float] | np.ndarray,
    *,
    score_scale: float = DEFAULT_SCORE_SCALE,
    score_offset: float = DEFAULT_SCORE_OFFSET,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    entity_weight: float = DEFAULT_ENTITY_WEIGHT,
    lexical_by_id: dict[str, set[str]] | None = None,
    entity_by_id: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    lexical_by_id = lexical_by_id or {}
    entity_by_id = entity_by_id or {}
    new_lex = lexical_by_id.get(new_record.memory_id)
    if new_lex is None:
        new_lex = _lexical_tokens(new_record.memory_text)
    new_ent = entity_by_id.get(new_record.memory_id)
    if new_ent is None:
        new_ent = _entity_tokens(new_record.memory_text, new_record.metadata)

    rows: list[dict[str, Any]] = []
    for old_rec, raw_score in zip(old_records, semantic_scores):
        semantic_cosine = float(raw_score)
        calibrated = _clip(float(score_scale) * semantic_cosine + float(score_offset))
        old_lex = lexical_by_id.get(old_rec.memory_id)
        if old_lex is None:
            old_lex = _lexical_tokens(old_rec.memory_text)
        old_ent = entity_by_id.get(old_rec.memory_id)
        if old_ent is None:
            old_ent = _entity_tokens(old_rec.memory_text, old_rec.metadata)
        lexical_overlap = _jaccard(new_lex, old_lex)
        entity_overlap = _entity_overlap(new_ent, old_ent)
        rerank_score = (
            float(semantic_weight) * calibrated
            + float(lexical_weight) * lexical_overlap
            + float(entity_weight) * entity_overlap
        )
        rows.append(
            {
                "id": old_rec.memory_id,
                "memory": old_rec.memory_text,
                "score": calibrated,
                "metadata": old_rec.metadata,
                "semantic_cosine": semantic_cosine,
                "calibrated_similarity": calibrated,
                "lexical_overlap": lexical_overlap,
                "entity_overlap": entity_overlap,
                "rerank_score": rerank_score,
                "relation_candidate_backend": "embedding_hybrid",
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -float(row.get("rerank_score", 0.0) or 0.0),
            -float(row.get("calibrated_similarity", 0.0) or 0.0),
            -float(row.get("semantic_cosine", 0.0) or 0.0),
            str(row.get("id", "")),
        ),
    )


def collect_embedding_hybrid_candidates(
    memory: Any,
    ordered: list[BudgetRecord],
    *,
    relation_search_top_k: int,
    embedding_overfetch_k: int = 0,
    score_scale: float = DEFAULT_SCORE_SCALE,
    score_offset: float = DEFAULT_SCORE_OFFSET,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    entity_weight: float = DEFAULT_ENTITY_WEIGHT,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Causal embedding overfetch plus lightweight lexical/entity reranking."""

    ordered = sorted(ordered, key=lambda r: (r.created_at_index, r.result_index, r.memory_id))
    overfetch_k = int(embedding_overfetch_k) if int(embedding_overfetch_k) > 0 else int(relation_search_top_k)
    overfetch_k = max(0, overfetch_k)
    output_k = max(0, int(relation_search_top_k))
    embeddings, embed_ms, embed_backend = embed_records(memory, ordered)
    lexical_by_id = {rec.memory_id: _lexical_tokens(rec.memory_text) for rec in ordered}
    entity_by_id = {rec.memory_id: _entity_tokens(rec.memory_text, rec.metadata) for rec in ordered}

    candidates: dict[str, list[dict[str, Any]]] = {}
    dot_queries = 0
    overfetch_candidate_count = 0
    candidate_count = 0
    t0 = now_ms()
    for i, rec in enumerate(ordered):
        if i == 0 or output_k <= 0 or overfetch_k <= 0:
            candidates[rec.memory_id] = []
            continue
        sims = embeddings[:i] @ embeddings[i]
        idx = _top_indices(sims, overfetch_k)
        dot_queries += 1
        old_records = [ordered[int(j)] for j in idx]
        old_scores = [float(sims[int(j)]) for j in idx]
        rows = rank_embedding_hybrid_candidates(
            rec,
            old_records,
            old_scores,
            score_scale=score_scale,
            score_offset=score_offset,
            semantic_weight=semantic_weight,
            lexical_weight=lexical_weight,
            entity_weight=entity_weight,
            lexical_by_id=lexical_by_id,
            entity_by_id=entity_by_id,
        )
        overfetch_candidate_count += len(rows)
        rows = rows[:output_k]
        candidate_count += len(rows)
        candidates[rec.memory_id] = rows
    neighbor_ms = now_ms() - t0
    stats = {
        "relation_candidate_backend": "embedding_hybrid",
        "future_memory_access": False,
        "relation_search_calls": 0,
        "embedding_backend": embed_backend,
        "embedding_compute_ms": embed_ms,
        "embedding_neighbor_ms": neighbor_ms,
        "embedding_dot_queries": dot_queries,
        "embedding_overfetch_k": overfetch_k,
        "embedding_candidate_count": candidate_count,
        "embedding_overfetch_candidate_count": overfetch_candidate_count,
        "candidate_count": candidate_count,
        "embedding_score_scale": float(score_scale),
        "embedding_score_offset": float(score_offset),
        "embedding_rerank_semantic_weight": float(semantic_weight),
        "embedding_rerank_lexical_weight": float(lexical_weight),
        "embedding_rerank_entity_weight": float(entity_weight),
    }
    return candidates, stats
