from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .external_budget import (
    BudgetRecord,
    _decision_base,
    _feature_map,
    _log_fn,
    normalize_policy,
    policy_metadata,
    safe_float,
    safe_int,
)
from .relation_candidates import (
    DEFAULT_ENTITY_WEIGHT,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_SCORE_OFFSET,
    DEFAULT_SCORE_SCALE,
    DEFAULT_SEMANTIC_WEIGHT,
    _entity_overlap,
    _entity_tokens,
    _jaccard,
    _lexical_tokens,
    embed_records,
    rank_embedding_hybrid_candidates,
)


CLUSTER_POLICY_SCHEMA = "hmem_cluster_first_budget_v1"
DEFAULT_DISTANCE_THRESHOLD = 0.38
DEFAULT_MAX_CLUSTER_SIZE = 48
DEFAULT_SUPPORT_THRESHOLD = 0.62
DEFAULT_DUPLICATE_THRESHOLD = 0.92
DEFAULT_UPDATE_THRESHOLD = 0.76
ADAPTIVE_RESERVE_POLICY = "hmem_cluster_hawkes_mu_adaptive_reserve"
ADAPTIVE_TARGET_RATIO = 0.75
ADAPTIVE_THRESHOLD_MIN = 0.20
ADAPTIVE_THRESHOLD_MAX = 0.62
ADAPTIVE_THRESHOLD_STEPS = 7
ADAPTIVE_RESERVE_RATIO = 0.30
ADAPTIVE_RARE_WEIGHT = 0.16
ADAPTIVE_COVERAGE_BONUS = 0.10
ADAPTIVE_REPEAT_PENALTY = 0.055
ADAPTIVE_REDUNDANCY_PENALTY = 0.16
CLUSTER_HAWKES_POLICIES = {
    "hmem_cluster_hawkes_mu",
    "hmem_cluster_hawkes_mu_only",
    "hmem_cluster_hawkes_mu_no_excite",
    "hmem_cluster_hawkes_mu_no_inhibit",
    "hmem_cluster_hawkes_mu_no_edges",
    ADAPTIVE_RESERVE_POLICY,
}

UPDATE_CUE_RE = re.compile(
    r"\b("
    r"actually|cancelled|changed|corrected|instead|left|moved|no longer|not anymore|"
    r"now|previously|replaced|stopped|switched|updated|used to"
    r")\b",
    re.I,
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
GENERIC_ENTITY_TOKENS = {
    "cap:user",
    "cap:assistant",
    "cap:speakera",
    "cap:speakerb",
    "cap:speaker_a",
    "cap:speaker_b",
}


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, safe_float(value, 0.0)))


def _order_key(rec: BudgetRecord) -> tuple[int, int, int, str]:
    return (rec.created_at_index, rec.result_index, rec.sequence_index, rec.memory_id)


def _stable_index(*parts: Any, modulo: int) -> int:
    raw = "||".join(str(p) for p in parts).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    return value % max(1, int(modulo))


def _hashed_text_embeddings(records: list[BudgetRecord], dims: int = 384) -> np.ndarray:
    mat = np.zeros((len(records), dims), dtype=np.float32)
    for i, rec in enumerate(records):
        tokens = TOKEN_RE.findall(str(rec.memory_text).lower())
        if not tokens:
            tokens = [rec.memory_id]
        for token in tokens:
            idx = _stable_index(token, modulo=dims)
            mat[i, idx] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def _record_embeddings(
    records: list[BudgetRecord],
    context: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    memory = context.get("memory")
    if memory is not None:
        try:
            embeddings, embed_ms, backend = embed_records(memory, records)
            if embeddings.shape[0] == len(records) and embeddings.size:
                return embeddings.astype(np.float32, copy=False), {
                    "embedding_backend": backend,
                    "embedding_compute_ms": embed_ms,
                    "embedding_fallback": False,
                }
        except Exception as exc:
            fallback_error = repr(exc)
        else:
            fallback_error = "empty_embeddings"
    else:
        fallback_error = "missing_memory_embedder"

    t0 = _now_ms()
    embeddings = _hashed_text_embeddings(records)
    return embeddings, {
        "embedding_backend": "deterministic_hashing_fallback",
        "embedding_compute_ms": _now_ms() - t0,
        "embedding_fallback": True,
        "embedding_fallback_reason": fallback_error,
    }


def _cluster_local_embedding_candidates(
    ordered: list[BudgetRecord],
    embeddings: np.ndarray,
    labels: np.ndarray,
    context: dict[str, Any],
    embedding_stats: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build legal embedding-hybrid relation candidates inside each cluster."""

    relation_search_top_k = max(0, safe_int(context.get("relation_search_top_k"), 80))
    embedding_overfetch_k = safe_int(context.get("embedding_overfetch_k"), 0)
    overfetch_k = embedding_overfetch_k if embedding_overfetch_k > 0 else relation_search_top_k
    overfetch_k = max(0, overfetch_k)
    score_scale = safe_float(context.get("embedding_score_scale"), DEFAULT_SCORE_SCALE)
    score_offset = safe_float(context.get("embedding_score_offset"), DEFAULT_SCORE_OFFSET)
    semantic_weight = safe_float(context.get("embedding_rerank_semantic_weight"), DEFAULT_SEMANTIC_WEIGHT)
    lexical_weight = safe_float(context.get("embedding_rerank_lexical_weight"), DEFAULT_LEXICAL_WEIGHT)
    entity_weight = safe_float(context.get("embedding_rerank_entity_weight"), DEFAULT_ENTITY_WEIGHT)

    lexical_by_id = {rec.memory_id: _lexical_tokens(rec.memory_text) for rec in ordered}
    entity_by_id = {rec.memory_id: _entity_tokens(rec.memory_text, rec.metadata) for rec in ordered}

    candidates: dict[str, list[dict[str, Any]]] = {}
    dot_queries = 0
    overfetch_candidate_count = 0
    candidate_count = 0
    t0 = _now_ms()
    for i, rec in enumerate(ordered):
        if i == 0 or relation_search_top_k <= 0 or overfetch_k <= 0:
            candidates[rec.memory_id] = []
            continue
        historical = [j for j in range(i) if int(labels[j]) == int(labels[i])]
        if not historical:
            candidates[rec.memory_id] = []
            continue
        sims = embeddings[historical] @ embeddings[i]
        dot_queries += 1
        ranked_positions = sorted(
            range(len(historical)),
            key=lambda pos: (-float(sims[pos]), historical[pos]),
        )[: min(overfetch_k, len(historical))]
        old_records = [ordered[historical[pos]] for pos in ranked_positions]
        old_scores = [float(sims[pos]) for pos in ranked_positions]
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
        rows = rows[:relation_search_top_k]
        for row in rows:
            row["relation_candidate_scope"] = "cluster_local"
            row["relation_candidate_cluster_id"] = int(labels[i])
        candidate_count += len(rows)
        candidates[rec.memory_id] = rows

    stats = {
        "relation_candidate_backend": "embedding_hybrid",
        "relation_candidate_scope": "cluster_local",
        "cluster_local_relation_candidates": True,
        "future_memory_access": False,
        "relation_search_calls": 0,
        "embedding_backend": embedding_stats.get("embedding_backend", ""),
        "embedding_compute_ms": safe_float(embedding_stats.get("embedding_compute_ms"), 0.0),
        "embedding_fallback": bool(embedding_stats.get("embedding_fallback", False)),
        "embedding_neighbor_ms": _now_ms() - t0,
        "embedding_dot_queries": dot_queries,
        "embedding_overfetch_k": overfetch_k,
        "embedding_candidate_count": candidate_count,
        "embedding_overfetch_candidate_count": overfetch_candidate_count,
        "candidate_count": candidate_count,
        "embedding_score_scale": score_scale,
        "embedding_score_offset": score_offset,
        "embedding_rerank_semantic_weight": semantic_weight,
        "embedding_rerank_lexical_weight": lexical_weight,
        "embedding_rerank_entity_weight": entity_weight,
    }
    if "embedding_fallback_reason" in embedding_stats:
        stats["embedding_fallback_reason"] = embedding_stats.get("embedding_fallback_reason", "")
    return candidates, stats


def _agglomerative_labels(embeddings: np.ndarray, distance_threshold: float) -> np.ndarray:
    n = int(embeddings.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    try:
        from sklearn.cluster import AgglomerativeClustering

        try:
            model = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=float(distance_threshold),
            )
        except TypeError:
            model = AgglomerativeClustering(
                n_clusters=None,
                affinity="cosine",
                linkage="average",
                distance_threshold=float(distance_threshold),
            )
        labels = model.fit_predict(embeddings)
    except Exception:
        labels = np.arange(n, dtype=np.int64)
    return np.asarray(labels, dtype=np.int64)


def _split_large_clusters(
    labels: np.ndarray,
    embeddings: np.ndarray,
    *,
    max_cluster_size: int,
    random_seed: int,
) -> np.ndarray:
    max_cluster_size = max(1, int(max_cluster_size))
    grouped: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels.tolist()):
        grouped[int(label)].append(idx)

    final = np.zeros_like(labels, dtype=np.int64)
    next_label = 0
    for _, indices in sorted(grouped.items(), key=lambda item: min(item[1])):
        if len(indices) <= max_cluster_size:
            for idx in indices:
                final[idx] = next_label
            next_label += 1
            continue

        n_sub = max(2, int(math.ceil(len(indices) / float(max_cluster_size))))
        sub_labels: np.ndarray
        try:
            from sklearn.cluster import MiniBatchKMeans

            model = MiniBatchKMeans(
                n_clusters=n_sub,
                random_state=int(random_seed),
                batch_size=max(64, min(len(indices), max_cluster_size * 4)),
                n_init=10,
            )
            sub_labels = np.asarray(model.fit_predict(embeddings[indices]), dtype=np.int64)
        except Exception:
            sub_labels = np.asarray([i // max_cluster_size for i in range(len(indices))], dtype=np.int64)

        subgroups: dict[int, list[int]] = defaultdict(list)
        for local_idx, sub_label in enumerate(sub_labels.tolist()):
            subgroups[int(sub_label)].append(indices[local_idx])
        for _, sub_indices in sorted(subgroups.items(), key=lambda item: min(item[1])):
            for idx in sub_indices:
                final[idx] = next_label
            next_label += 1
    return final


def _cluster_members(labels: np.ndarray) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels.tolist()):
        grouped[int(label)].append(idx)
    return dict(sorted(grouped.items(), key=lambda item: min(item[1])))


def _adaptive_cluster_labels(
    embeddings: np.ndarray,
    *,
    budget: int,
    context: dict[str, Any],
    default_threshold: float,
    max_cluster_size: int,
    random_seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = int(embeddings.shape[0])
    if n <= 1 or budget <= 0:
        labels = _agglomerative_labels(embeddings, default_threshold)
        labels = _split_large_clusters(labels, embeddings, max_cluster_size=max_cluster_size, random_seed=random_seed)
        return labels, {
            "adaptive_threshold_enabled": False,
            "adaptive_distance_threshold": default_threshold,
            "adaptive_target_cluster_count": "",
            "adaptive_initial_cluster_count": len(_cluster_members(labels)),
        }

    ratio = safe_float(context.get("cluster_adaptive_target_ratio"), ADAPTIVE_TARGET_RATIO)
    ratio = max(0.20, min(1.00, ratio))
    target = max(1, min(n, int(math.ceil(float(budget) * ratio))))
    lo = safe_float(context.get("cluster_adaptive_threshold_min"), ADAPTIVE_THRESHOLD_MIN)
    hi = safe_float(context.get("cluster_adaptive_threshold_max"), ADAPTIVE_THRESHOLD_MAX)
    if hi < lo:
        lo, hi = hi, lo
    steps = max(1, safe_int(context.get("cluster_adaptive_threshold_steps"), ADAPTIVE_THRESHOLD_STEPS))

    initial = _agglomerative_labels(embeddings, default_threshold)
    initial = _split_large_clusters(initial, embeddings, max_cluster_size=max_cluster_size, random_seed=random_seed)
    initial_count = len(_cluster_members(initial))
    if initial_count <= target:
        return initial, {
            "adaptive_threshold_enabled": True,
            "adaptive_distance_threshold": default_threshold,
            "adaptive_target_cluster_count": target,
            "adaptive_initial_cluster_count": initial_count,
        }

    best_labels: np.ndarray | None = None
    best_threshold = default_threshold
    best_count = initial_count
    low = lo
    high = hi
    for _ in range(steps):
        mid = (low + high) / 2.0
        labels = _agglomerative_labels(embeddings, mid)
        labels = _split_large_clusters(labels, embeddings, max_cluster_size=max_cluster_size, random_seed=random_seed)
        count = len(_cluster_members(labels))
        if count <= target:
            best_labels = labels
            best_threshold = mid
            best_count = count
            high = mid
        else:
            low = mid

    if best_labels is None:
        best_labels = _agglomerative_labels(embeddings, hi)
        best_labels = _split_large_clusters(best_labels, embeddings, max_cluster_size=max_cluster_size, random_seed=random_seed)
        best_threshold = hi
        best_count = len(_cluster_members(best_labels))

    return best_labels, {
        "adaptive_threshold_enabled": True,
        "adaptive_distance_threshold": best_threshold,
        "adaptive_target_cluster_count": target,
        "adaptive_initial_cluster_count": initial_count,
        "adaptive_final_cluster_count": best_count,
        "adaptive_target_ratio": ratio,
        "adaptive_threshold_min": lo,
        "adaptive_threshold_max": hi,
        "adaptive_threshold_steps": steps,
    }


def _centrality_and_support(
    members: dict[int, list[int]],
    embeddings: np.ndarray,
    support_threshold: float,
) -> tuple[dict[int, float], dict[int, float], dict[int, int]]:
    centrality: dict[int, float] = {}
    support: dict[int, float] = {}
    support_count: dict[int, int] = {}
    for indices in members.values():
        if len(indices) == 1:
            centrality[indices[0]] = 1.0
            support[indices[0]] = 0.0
            support_count[indices[0]] = 0
            continue
        sims = np.clip(embeddings[indices] @ embeddings[indices].T, -1.0, 1.0)
        np.fill_diagonal(sims, 0.0)
        central_raw = np.maximum(sims, 0.0).mean(axis=1)
        support_raw = np.maximum(sims - float(support_threshold), 0.0).sum(axis=1)
        max_support = float(np.max(support_raw)) if support_raw.size else 0.0
        for local_idx, global_idx in enumerate(indices):
            centrality[global_idx] = _clip01(float(central_raw[local_idx]))
            support[global_idx] = float(support_raw[local_idx] / max_support) if max_support > 1e-12 else 0.0
            support_count[global_idx] = int(np.sum(sims[local_idx] >= float(support_threshold)))
    return centrality, support, support_count


def _quality_score(
    rec: BudgetRecord,
    features: dict[str, float],
    centrality: float,
) -> float:
    return (
        0.46 * _clip01(features.get("recency_norm", 0.0))
        + 0.36 * _clip01(features.get("info_norm", 0.0))
        + 0.18 * _clip01(centrality)
        + 1e-6 * rec.order
    )


def _same_fact_gate(
    sim: float,
    lexical_overlap: float,
    entity_overlap: float,
    *,
    sim_threshold: float,
) -> bool:
    if sim >= max(0.98, sim_threshold + 0.05):
        return True
    if sim < sim_threshold:
        return False
    return lexical_overlap >= 0.72 or entity_overlap >= 0.50


def _same_entity_update_gate(sim: float, lexical_overlap: float, entity_overlap: float, *, sim_threshold: float) -> bool:
    if sim < sim_threshold:
        return False
    return entity_overlap >= 0.34 or lexical_overlap >= 0.42 or sim >= 0.88


def _suppression_maps(
    policy: str,
    records: list[BudgetRecord],
    members: dict[int, list[int]],
    embeddings: np.ndarray,
    features: dict[str, dict[str, float]],
    centrality: dict[int, float],
    context: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    if policy != "hmem_cluster_support_update":
        return {}, {}

    duplicate_threshold = safe_float(context.get("cluster_duplicate_threshold"), DEFAULT_DUPLICATE_THRESHOLD)
    update_threshold = safe_float(context.get("cluster_update_threshold"), DEFAULT_UPDATE_THRESHOLD)
    lexical_by_idx = {idx: _lexical_tokens(records[idx].memory_text) for idx in range(len(records))}
    entity_by_idx = {idx: _entity_tokens(records[idx].memory_text, records[idx].metadata) for idx in range(len(records))}
    quality_by_idx = {
        idx: _quality_score(records[idx], features.get(records[idx].memory_id, {}), centrality.get(idx, 0.0))
        for idx in range(len(records))
    }

    duplicate_by: dict[str, str] = {}
    update_by: dict[str, str] = {}
    for indices in members.values():
        if len(indices) <= 1:
            continue
        sims = np.clip(embeddings[indices] @ embeddings[indices].T, -1.0, 1.0)
        reps: list[int] = []
        for idx in sorted(indices, key=lambda i: (-quality_by_idx[i], -records[i].order, records[i].memory_id)):
            matched_rep = ""
            for rep_idx in reps:
                local_i = indices.index(idx)
                local_j = indices.index(rep_idx)
                sim = float(sims[local_i, local_j])
                lex = _jaccard(lexical_by_idx[idx], lexical_by_idx[rep_idx])
                ent = _entity_overlap(entity_by_idx[idx], entity_by_idx[rep_idx])
                if _same_fact_gate(sim, lex, ent, sim_threshold=duplicate_threshold):
                    matched_rep = records[rep_idx].memory_id
                    break
            if matched_rep:
                duplicate_by[records[idx].memory_id] = matched_rep
            else:
                reps.append(idx)

        ordered = sorted(indices, key=lambda i: _order_key(records[i]))
        local_pos = {idx: pos for pos, idx in enumerate(indices)}
        for old_idx in ordered:
            old_rec = records[old_idx]
            if old_rec.memory_id in update_by:
                continue
            for new_idx in ordered:
                if _order_key(records[new_idx]) <= _order_key(old_rec):
                    continue
                new_rec = records[new_idx]
                if new_rec.memory_id in duplicate_by:
                    continue
                cue = bool(UPDATE_CUE_RE.search(new_rec.memory_text))
                if not cue:
                    continue
                sim = float(sims[local_pos[old_idx], local_pos[new_idx]])
                lex = _jaccard(lexical_by_idx[old_idx], lexical_by_idx[new_idx])
                ent = _entity_overlap(entity_by_idx[old_idx], entity_by_idx[new_idx])
                if _same_entity_update_gate(sim, lex, ent, sim_threshold=update_threshold):
                    update_by[old_rec.memory_id] = new_rec.memory_id
                    break
    return duplicate_by, update_by


def _cluster_score(
    policy: str,
    *,
    centrality: float,
    support: float,
    info: float,
    recency: float,
    duplicate_suppressed: bool,
    update_suppressed: bool,
) -> float:
    if policy == "hmem_cluster_recency":
        score = 0.50 * centrality + 0.20 * info + 0.30 * recency
    elif policy in {"hmem_cluster_support", "hmem_cluster_support_update"}:
        score = 0.42 * centrality + 0.32 * support + 0.16 * info + 0.10 * recency
    else:
        score = 0.68 * centrality + 0.20 * info + 0.12 * recency

    if duplicate_suppressed:
        score -= 0.85
    if update_suppressed:
        score -= 1.15
    return float(score)


def _cluster_salience(indices: list[int], records: list[BudgetRecord], features: dict[str, dict[str, float]]) -> float:
    if not indices:
        return 0.0
    infos = [_clip01(features.get(records[idx].memory_id, {}).get("info_norm", 0.0)) for idx in indices]
    recencies = [_clip01(features.get(records[idx].memory_id, {}).get("recency_norm", 0.0)) for idx in indices]
    size = len(indices)
    return 0.5 * (sum(infos) / size) + 0.3 * (sum(recencies) / size) + 0.2 * math.log(max(1, size))


def _allocate_cluster_quotas(
    members: dict[int, list[int]],
    records: list[BudgetRecord],
    features: dict[str, dict[str, float]],
    budget: int,
) -> tuple[dict[int, int], dict[int, float], dict[int, float], list[int], bool]:
    cluster_ids = list(members)
    if budget <= 0:
        quotas = {cid: len(indices) for cid, indices in members.items()}
        salience = {cid: _cluster_salience(indices, records, features) for cid, indices in members.items()}
        priority = {
            cid: max(
                (
                    _clip01(features.get(records[idx].memory_id, {}).get("info_norm", 0.0))
                    + _clip01(features.get(records[idx].memory_id, {}).get("recency_norm", 0.0))
                )
                for idx in indices
            )
            for cid, indices in members.items()
        }
        order = sorted(cluster_ids, key=lambda cid: (-priority[cid], -salience[cid], cid))
        return quotas, salience, priority, order, False

    salience = {cid: _cluster_salience(indices, records, features) for cid, indices in members.items()}
    priority = {
        cid: max(
            (
                _clip01(features.get(records[idx].memory_id, {}).get("info_norm", 0.0))
                + _clip01(features.get(records[idx].memory_id, {}).get("recency_norm", 0.0))
            )
            for idx in indices
        )
        for cid, indices in members.items()
    }
    cluster_order = sorted(cluster_ids, key=lambda cid: (-priority[cid], -salience[cid], cid))
    if len(cluster_ids) > budget:
        selected = set(cluster_order[:budget])
        quotas = {cid: (1 if cid in selected else 0) for cid in cluster_ids}
        return quotas, salience, priority, cluster_order, True

    quotas = {cid: 1 for cid in cluster_ids}
    remaining = max(0, int(budget) - len(cluster_ids))
    if remaining <= 0:
        return quotas, salience, priority, cluster_order, False

    weights = {
        cid: math.sqrt(len(members[cid])) * max(1e-9, salience[cid])
        for cid in cluster_ids
        if len(members[cid]) > quotas[cid]
    }
    while remaining > 0 and weights:
        total_weight = sum(weights.values())
        exact = {cid: remaining * weights[cid] / total_weight for cid in weights}
        additions = {cid: min(len(members[cid]) - quotas[cid], int(math.floor(exact[cid]))) for cid in weights}
        added = sum(additions.values())
        if added == 0:
            for cid in sorted(weights, key=lambda c: (-(exact[c] - math.floor(exact[c])), -priority[c], c)):
                if remaining <= 0:
                    break
                if quotas[cid] < len(members[cid]):
                    additions[cid] += 1
                    remaining -= 1
            for cid, inc in additions.items():
                quotas[cid] += inc
        else:
            for cid, inc in additions.items():
                quotas[cid] += inc
            remaining -= added
            leftovers = sorted(weights, key=lambda c: (-(exact[c] - math.floor(exact[c])), -priority[c], c))
            for cid in leftovers:
                if remaining <= 0:
                    break
                if quotas[cid] < len(members[cid]):
                    quotas[cid] += 1
                    remaining -= 1
        weights = {
            cid: math.sqrt(len(members[cid])) * max(1e-9, salience[cid])
            for cid in cluster_ids
            if len(members[cid]) > quotas[cid]
        }
    return quotas, salience, priority, cluster_order, False


def _normalize_idx_scores(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    vals = list(values.values())
    lo = min(vals)
    hi = max(vals)
    if hi - lo <= 1e-12:
        return {idx: 0.5 for idx in values}
    return {idx: (float(value) - lo) / (hi - lo) for idx, value in values.items()}


def _source_turn_count(rec: BudgetRecord) -> int:
    raw_values: list[Any] = [
        rec.source_turn_id,
        rec.turn_id,
        rec.evidence_id,
        rec.metadata.get("source_turn_id") if isinstance(rec.metadata, dict) else "",
        rec.metadata.get("source_turn_ids") if isinstance(rec.metadata, dict) else "",
        rec.extracted.get("source_turn_id") if isinstance(rec.extracted, dict) else "",
    ]
    turns: set[str] = set()
    for value in raw_values:
        if isinstance(value, (list, tuple, set)):
            items = value
        else:
            items = re.split(r"[,;\s]+", str(value or ""))
        for item in items:
            token = str(item).strip()
            if token:
                turns.add(token)
    return max(1, len(turns))


def _rare_fact_scores(
    records: list[BudgetRecord],
    features: dict[str, dict[str, float]],
    members: dict[int, list[int]],
) -> tuple[dict[int, float], dict[int, dict[str, float]], dict[int, set[str]], dict[int, set[str]]]:
    lexical_by_idx = {idx: _lexical_tokens(rec.memory_text) for idx, rec in enumerate(records)}
    entity_by_idx: dict[int, set[str]] = {}
    entity_freq: Counter[str] = Counter()
    singleton_idx = {indices[0] for indices in members.values() if len(indices) == 1}

    for idx, rec in enumerate(records):
        entities = {
            ent
            for ent in _entity_tokens(rec.memory_text, rec.metadata)
            if ent not in GENERIC_ENTITY_TOKENS
        }
        entity_by_idx[idx] = entities
        for ent in entities:
            if ent.startswith(("cap:", "date:", "month:", "num:")):
                entity_freq[ent] += 1

    scores: dict[int, float] = {}
    stats: dict[int, dict[str, float]] = {}
    for idx, rec in enumerate(records):
        entities = entity_by_idx[idx]
        specific_entities = [e for e in entities if e.startswith(("cap:", "date:", "month:", "num:"))]
        numeric_entities = [e for e in entities if e.startswith(("date:", "month:", "num:"))]
        cap_entities = [e for e in entities if e.startswith("cap:")]
        rarity_terms = [1.0 / math.sqrt(max(1, entity_freq.get(e, 1))) for e in specific_entities]
        entity_rarity = sum(rarity_terms) / max(1, len(rarity_terms))
        specificity = min(
            1.0,
            0.11 * len(numeric_entities)
            + 0.055 * len(cap_entities)
            + 0.020 * min(10, len(lexical_by_idx[idx])),
        )
        source_span = min(1.0, _source_turn_count(rec) / 4.0)
        feat = features.get(rec.memory_id, {})
        info = _clip01(feat.get("info_norm", 0.0))
        recency = _clip01(feat.get("recency_norm", 0.0))
        singleton = 1.0 if idx in singleton_idx else 0.0
        score = _clip01(
            0.30 * info
            + 0.25 * specificity
            + 0.20 * entity_rarity
            + 0.10 * source_span
            + 0.10 * singleton
            + 0.05 * (1.0 - recency)
        )
        scores[idx] = score
        stats[idx] = {
            "rare_fact_score": score,
            "rare_fact_specificity": specificity,
            "rare_fact_entity_rarity": entity_rarity,
            "rare_fact_entity_count": float(len(specific_entities)),
            "rare_fact_numeric_count": float(len(numeric_entities)),
            "rare_fact_source_turn_count": float(_source_turn_count(rec)),
            "rare_fact_singleton": singleton,
        }
    return scores, stats, lexical_by_idx, entity_by_idx


def _selection_redundancy(
    idx: int,
    selected: list[int],
    *,
    embeddings: np.ndarray,
    lexical_by_idx: dict[int, set[str]],
    entity_by_idx: dict[int, set[str]],
) -> float:
    if not selected:
        return 0.0
    best = 0.0
    for prev in selected:
        lex = _jaccard(lexical_by_idx.get(idx, set()), lexical_by_idx.get(prev, set()))
        ent = _entity_overlap(entity_by_idx.get(idx, set()), entity_by_idx.get(prev, set()))
        sim = 0.0
        if embeddings.size:
            sim = max(0.0, float(embeddings[idx] @ embeddings[prev]))
        sem_gate = _clip01((sim - 0.82) / 0.18)
        best = max(best, 0.45 * lex + 0.35 * ent + 0.20 * sem_gate)
    return _clip01(best)


def _adaptive_soft_select(
    records: list[BudgetRecord],
    *,
    budget: int,
    members: dict[int, list[int]],
    record_info: dict[str, dict[str, Any]],
    features: dict[str, dict[str, float]],
    embeddings: np.ndarray,
    context: dict[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    n = len(records)
    raw_scores = {
        idx: safe_float(record_info[rec.memory_id].get("cluster_score"), 0.0)
        for idx, rec in enumerate(records)
    }
    hawkes_norm = _normalize_idx_scores(raw_scores)
    rare_scores, rare_stats, lexical_by_idx, entity_by_idx = _rare_fact_scores(records, features, members)
    for idx, rec in enumerate(records):
        info = record_info[rec.memory_id]
        info.update(rare_stats[idx])
        info["soft_hawkes_score"] = hawkes_norm.get(idx, 0.0)
        info["soft_selection_score"] = 0.0
        info["soft_redundancy_penalty"] = 0.0
        info["soft_cluster_repeat_penalty"] = 0.0
        info["soft_cluster_coverage_bonus"] = 0.0
        info["selection_bucket"] = ""
        info["adaptive_reserve_score"] = 0.0
        info["soft_selection_enabled"] = True

    if budget <= 0 or budget >= n:
        selected = sorted(
            range(n),
            key=lambda idx: (
                -hawkes_norm.get(idx, 0.0),
                -rare_scores.get(idx, 0.0),
                -records[idx].order,
                records[idx].memory_id,
            ),
        )
        for idx in selected:
            rec = records[idx]
            info = record_info[rec.memory_id]
            info["selection_bucket"] = "all"
            info["soft_selection_score"] = hawkes_norm.get(idx, 0.0)
        return selected, {
            "adaptive_reserve_ratio": 0.0,
            "adaptive_reserve_target_count": 0,
            "adaptive_reserve_selected_count": 0,
            "adaptive_soft_selected_count": len(selected),
        }

    reserve_ratio = safe_float(context.get("cluster_rare_fact_reserve_ratio"), ADAPTIVE_RESERVE_RATIO)
    reserve_ratio = max(0.0, min(0.80, reserve_ratio))
    rare_weight = safe_float(context.get("cluster_soft_rare_weight"), ADAPTIVE_RARE_WEIGHT)
    coverage_bonus = safe_float(context.get("cluster_soft_coverage_bonus"), ADAPTIVE_COVERAGE_BONUS)
    repeat_penalty = safe_float(context.get("cluster_soft_repeat_penalty"), ADAPTIVE_REPEAT_PENALTY)
    redundancy_penalty = safe_float(context.get("cluster_soft_redundancy_penalty"), ADAPTIVE_REDUNDANCY_PENALTY)
    coverage_floor_enabled = bool(context.get("cluster_soft_coverage_floor", True))

    selected: list[int] = []
    selected_set: set[int] = set()
    selected_by_cluster: Counter[int] = Counter()

    def component(idx: int, *, reserve: bool) -> dict[str, float]:
        rec = records[idx]
        info = record_info[rec.memory_id]
        cid = safe_int(info.get("cluster_id"), 0)
        repeat_count = selected_by_cluster.get(cid, 0)
        redundancy = _selection_redundancy(
            idx,
            selected,
            embeddings=embeddings,
            lexical_by_idx=lexical_by_idx,
            entity_by_idx=entity_by_idx,
        )
        first_bonus = coverage_bonus if repeat_count == 0 else 0.0
        repeat_cost = repeat_penalty * repeat_count
        if reserve:
            score = (
                0.52 * rare_scores.get(idx, 0.0)
                + 0.26 * hawkes_norm.get(idx, 0.0)
                + 0.12 * _clip01(info.get("info_score", 0.0))
                + 0.10 * first_bonus
                - 0.60 * repeat_cost
                - redundancy_penalty * redundancy
            )
        else:
            score = (
                0.70 * hawkes_norm.get(idx, 0.0)
                + rare_weight * rare_scores.get(idx, 0.0)
                + first_bonus
                - repeat_cost
                - redundancy_penalty * redundancy
            )
        return {
            "score": float(score),
            "redundancy": redundancy,
            "coverage_bonus": first_bonus,
            "repeat_penalty": repeat_cost,
        }

    def mark_selected(idx: int, comp: dict[str, float], bucket: str) -> int:
        selected.append(idx)
        selected_set.add(idx)
        cid = safe_int(record_info[records[idx].memory_id].get("cluster_id"), 0)
        selected_by_cluster[cid] += 1
        info = record_info[records[idx].memory_id]
        info["selection_bucket"] = bucket
        info["soft_selection_score"] = comp["score"]
        info["adaptive_reserve_score"] = comp["score"] if bucket == "reserve" else 0.0
        info["soft_redundancy_penalty"] = comp["redundancy"]
        info["soft_cluster_coverage_bonus"] = comp["coverage_bonus"]
        info["soft_cluster_repeat_penalty"] = comp["repeat_penalty"]
        return idx

    def choose_one(*, reserve: bool) -> int | None:
        candidates = []
        for idx in range(n):
            if idx in selected_set:
                continue
            comp = component(idx, reserve=reserve)
            candidates.append((idx, comp))
        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                -item[1]["score"],
                -rare_scores.get(item[0], 0.0),
                -hawkes_norm.get(item[0], 0.0),
                -records[item[0]].order,
                records[item[0]].memory_id,
            )
        )
        idx, comp = candidates[0]
        return mark_selected(idx, comp, "reserve" if reserve else "soft")

    coverage_floor_count = 0
    if coverage_floor_enabled and len(members) <= int(budget):
        floor_cluster_order = sorted(
            members,
            key=lambda cid: (
                -max(safe_float(record_info[records[idx].memory_id].get("cluster_priority"), 0.0) for idx in members[cid]),
                cid,
            ),
        )
        for cid in floor_cluster_order:
            if len(selected) >= int(budget):
                break
            candidates = []
            for idx in members[cid]:
                if idx in selected_set:
                    continue
                comp = component(idx, reserve=False)
                candidates.append((idx, comp))
            if not candidates:
                continue
            candidates.sort(
                key=lambda item: (
                    -hawkes_norm.get(item[0], 0.0),
                    -safe_float(record_info[records[item[0]].memory_id].get("cluster_score"), 0.0),
                    -rare_scores.get(item[0], 0.0),
                    -records[item[0]].order,
                    records[item[0]].memory_id,
                )
            )
            mark_selected(candidates[0][0], candidates[0][1], "coverage")
            coverage_floor_count += 1

    remaining_slots = max(0, int(budget) - len(selected))
    reserve_target = min(remaining_slots, int(round(float(remaining_slots) * reserve_ratio))) if reserve_ratio > 0 else 0
    for _ in range(reserve_target):
        if choose_one(reserve=True) is None:
            break
    while len(selected) < int(budget):
        if choose_one(reserve=False) is None:
            break

    for idx in range(n):
        rec = records[idx]
        info = record_info[rec.memory_id]
        cid = safe_int(info.get("cluster_id"), 0)
        info["cluster_quota"] = selected_by_cluster.get(cid, 0)
        info["soft_selected_count_in_cluster"] = selected_by_cluster.get(cid, 0)
        if idx not in selected_set:
            comp = component(idx, reserve=False)
            info["soft_selection_score"] = comp["score"]
            info["soft_redundancy_penalty"] = comp["redundancy"]
            info["soft_cluster_coverage_bonus"] = comp["coverage_bonus"]
            info["soft_cluster_repeat_penalty"] = comp["repeat_penalty"]

    return selected, {
        "adaptive_reserve_ratio": reserve_ratio,
        "adaptive_reserve_target_count": reserve_target,
        "adaptive_reserve_selected_count": sum(1 for idx in selected if record_info[records[idx].memory_id].get("selection_bucket") == "reserve"),
        "adaptive_coverage_floor_enabled": coverage_floor_enabled,
        "adaptive_coverage_floor_selected_count": coverage_floor_count,
        "adaptive_soft_selected_count": sum(1 for idx in selected if record_info[records[idx].memory_id].get("selection_bucket") in {"coverage", "soft"}),
        "cluster_soft_rare_weight": rare_weight,
        "cluster_soft_coverage_bonus": coverage_bonus,
        "cluster_soft_repeat_penalty": repeat_penalty,
        "cluster_soft_redundancy_penalty": redundancy_penalty,
    }


def rank_cluster_budget_records(
    method: str,
    records: list[BudgetRecord],
    budget: int,
    context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    context = context or {}
    policy = normalize_policy(method)
    if policy not in {
        "hmem_cluster_only",
        "hmem_cluster_recency",
        "hmem_cluster_support",
        "hmem_cluster_support_update",
        *CLUSTER_HAWKES_POLICIES,
    }:
        raise ValueError(f"Unsupported cluster budget policy: {method}")
    if not records:
        return []

    ordered = sorted(records, key=_order_key)
    features = _feature_map(ordered, feature_names={"info_norm", "recency_norm", "has_update", "has_negative"})
    distance_threshold = safe_float(context.get("cluster_distance_threshold"), DEFAULT_DISTANCE_THRESHOLD)
    max_cluster_size = safe_int(context.get("cluster_max_cluster_size"), DEFAULT_MAX_CLUSTER_SIZE)
    support_threshold = safe_float(context.get("cluster_support_threshold"), DEFAULT_SUPPORT_THRESHOLD)
    random_seed = safe_int(context.get("cluster_random_seed"), 13)
    adaptive_selection = policy == ADAPTIVE_RESERVE_POLICY
    refinement_repair = bool(context.get("cluster_refinement_repair", False))
    if refinement_repair and policy not in {
        "hmem_cluster_hawkes_mu", "hmem_cluster_hawkes_mu_no_inhibit", "hmem_cluster_hawkes_mu_only",
    }:
        raise ValueError("Refinement repair requires the positive-only or mu-only cluster controller")

    embeddings, embedding_stats = _record_embeddings(ordered, context)
    t0 = _now_ms()
    if adaptive_selection:
        labels, adaptive_cluster_stats = _adaptive_cluster_labels(
            embeddings,
            budget=int(budget),
            context=context,
            default_threshold=distance_threshold,
            max_cluster_size=max_cluster_size,
            random_seed=random_seed,
        )
        distance_threshold = safe_float(adaptive_cluster_stats.get("adaptive_distance_threshold"), distance_threshold)
    else:
        labels = _agglomerative_labels(embeddings, distance_threshold)
        labels = _split_large_clusters(labels, embeddings, max_cluster_size=max_cluster_size, random_seed=random_seed)
        adaptive_cluster_stats = {
            "adaptive_threshold_enabled": False,
            "adaptive_distance_threshold": "",
            "adaptive_target_cluster_count": "",
            "adaptive_initial_cluster_count": "",
        }
    cluster_ms = _now_ms() - t0

    members = _cluster_members(labels)
    centrality, support, support_count = _centrality_and_support(members, embeddings, support_threshold)
    duplicate_by, update_by = _suppression_maps(policy, ordered, members, embeddings, features, centrality, context)
    quotas, salience, priority, cluster_order, cluster_over_budget = _allocate_cluster_quotas(
        members,
        ordered,
        features,
        int(budget),
    )

    cluster_hawkes = policy in CLUSTER_HAWKES_POLICIES
    hawkes_info_by_id: dict[str, dict[str, Any]] = {}
    if cluster_hawkes:
        candidate_rows_by_id, candidate_stats = _cluster_local_embedding_candidates(
            ordered,
            embeddings,
            labels,
            context,
            embedding_stats,
        )
        hawkes_context = dict(context)
        hawkes_context.update(
            {
                "relation_candidate_backend": "embedding_hybrid",
                "precomputed_relation_candidate_rows_by_id": candidate_rows_by_id,
                "precomputed_relation_candidate_stats": candidate_stats,
            }
        )
        from .hmem_event_pressure_minimal_policy import build_event_pressure_minimal_surface

        surface = build_event_pressure_minimal_surface(policy, ordered, budget, hawkes_context, emit_logs=True)
        controller = surface["controller"]
        mem_records = surface["mem_records"]
        hawkes_scores: dict[str, float] = surface["scores"]
        manifest: dict[str, Any] = surface.get("manifest", {}) if isinstance(surface.get("manifest"), dict) else {}
        relation_candidate_backend = str(manifest.get("relation_candidate_backend") or "embedding_hybrid")
        relation_classifier_mode = str(manifest.get("relation_classifier_mode") or "cascade")
        suffix = policy.removeprefix("hmem_cluster_hawkes")
        relation_classifier = "legacy_cascade_event_pressure_minimal_cluster_embedding_hybrid" + suffix
        learned_policy_variant = "hmem_event_pressure_minimal_cluster_embedding_hybrid" + suffix
        use_llm_relation_judge = bool(context.get("use_llm_relation_judge", False))
        for rec in ordered:
            mem_rec = mem_records[rec.memory_id]
            state = controller.state(mem_rec)
            score, positive, negative, _, score_no_mu = controller.pressure(state, mem_rec.created_at)
            mu_features = state.mu_features
            hawkes_info_by_id[rec.memory_id] = {
                "hawkes_budget_score": float(hawkes_scores.get(rec.memory_id, 0.0)),
                "hmem_epm_score": score,
                "hmem_epm_mu": state.mu,
                "hmem_epm_mu_freq_norm": mu_features.get("freq_norm", 0.0),
                "hmem_epm_mu_semantic_support_norm": mu_features.get("semantic_support_norm", 0.0),
                "hmem_epm_mu_info_norm": mu_features.get("info_norm", 0.0),
                "hmem_epm_mu_recency_norm": mu_features.get("recency_norm", 0.0),
                "hmem_epm_mu_raw": mu_features.get("mu_raw", 0.0),
                "hmem_epm_mu_observed_frequency": mu_features.get("observed_frequency", 0.0),
                "hmem_epm_mu_semantic_support_sum": mu_features.get("semantic_support_sum", 0.0),
                "hmem_epm_relation_excite_prior": mu_features.get("relation_excite_prior", 0.0),
                "hmem_epm_score_no_mu": score_no_mu,
                "hmem_epm_score_with_mu": score,
                "hmem_epm_positive_pressure": positive,
                "hmem_epm_negative_pressure": negative,
                "hmem_epm_p_prior": state.p_prior,
                "hmem_epm_n_prior": state.n_prior,
                "hmem_epm_p_short": state.p_short,
                "hmem_epm_p_long": state.p_long,
                "hmem_epm_n_short": state.n_short,
                "hmem_epm_n_long": state.n_long,
                "hmem_epm_positive_events": state.counts.get("positive_events", 0),
                "hmem_epm_negative_events": state.counts.get("negative_events", 0),
                "hmem_epm_omega_short": controller.omega_short,
                "hmem_epm_omega_long": controller.omega_long,
                "hmem_epm_duplicate_of": state.duplicate_of,
                "hmem_epm_contradicted_by": state.contradicted_by,
                "relation_classifier": relation_classifier,
                "relation_classifier_mode": relation_classifier_mode,
                "relation_candidate_backend": relation_candidate_backend,
                "relation_candidate_scope": "cluster_local",
                "use_llm_relation_judge": use_llm_relation_judge,
                "learned_policy_variant": learned_policy_variant,
                "hmem_ranking_score": controller.ranking_score_name(),
            }

    record_info: dict[str, dict[str, Any]] = {}
    ranked_by_cluster: dict[int, list[int]] = {}
    for cid, indices in members.items():
        cluster_ranked: list[tuple[float, int]] = []
        for idx in indices:
            rec = ordered[idx]
            feat = features.get(rec.memory_id, {})
            info = _clip01(feat.get("info_norm", 0.0))
            recency = _clip01(feat.get("recency_norm", 0.0))
            duplicate_suppressed = rec.memory_id in duplicate_by
            update_suppressed = rec.memory_id in update_by
            allocation_score = _cluster_score(
                policy,
                centrality=_clip01(centrality.get(idx, 0.0)),
                support=_clip01(support.get(idx, 0.0)),
                info=info,
                recency=recency,
                duplicate_suppressed=duplicate_suppressed,
                update_suppressed=update_suppressed,
            )
            hawkes_info = hawkes_info_by_id.get(rec.memory_id, {})
            score = safe_float(hawkes_info.get("hawkes_budget_score"), allocation_score) if cluster_hawkes else allocation_score
            record_info[rec.memory_id] = {
                "cluster_id": cid,
                "cluster_size": len(indices),
                "cluster_quota": quotas.get(cid, 0),
                "cluster_score": score,
                "cluster_allocation_score": allocation_score,
                "cluster_centrality_score": _clip01(centrality.get(idx, 0.0)),
                "support_score": _clip01(support.get(idx, 0.0)),
                "support_neighbor_count": support_count.get(idx, 0),
                "recency_score": recency,
                "info_score": info,
                "cluster_salience": salience.get(cid, 0.0),
                "cluster_priority": priority.get(cid, 0.0),
                "cluster_over_budget": cluster_over_budget,
                "duplicate_suppressed": duplicate_suppressed,
                "duplicate_suppressed_by": duplicate_by.get(rec.memory_id, ""),
                "update_suppressed": update_suppressed,
                "update_suppressed_by": update_by.get(rec.memory_id, ""),
            }
            record_info[rec.memory_id].update(hawkes_info)
            cluster_ranked.append((score, idx))
        ranked = [
            idx
            for _, idx in sorted(
                cluster_ranked,
                key=lambda item: (
                    -item[0],
                    -ordered[item[1]].order,
                    ordered[item[1]].memory_id,
                ),
            )
        ]
        ranked_by_cluster[cid] = ranked
        for local_rank, idx in enumerate(ranked, start=1):
            record_info[ordered[idx].memory_id]["cluster_rank"] = local_rank
            record_info[ordered[idx].memory_id]["cluster_representative"] = local_rank == 1

    if adaptive_selection:
        selected, adaptive_selection_stats = _adaptive_soft_select(
            ordered,
            budget=int(budget),
            members=members,
            record_info=record_info,
            features=features,
            embeddings=embeddings,
            context=context,
        )
    else:
        adaptive_selection_stats = {
            "adaptive_reserve_ratio": "",
            "adaptive_reserve_target_count": "",
            "adaptive_reserve_selected_count": "",
            "adaptive_coverage_floor_enabled": "",
            "adaptive_coverage_floor_selected_count": "",
            "adaptive_soft_selected_count": "",
        }
        selected = []
        max_quota = max(quotas.values(), default=0)
        for local_rank in range(max_quota):
            for cid in cluster_order:
                if quotas.get(cid, 0) <= local_rank:
                    continue
                ranked = ranked_by_cluster.get(cid, [])
                if local_rank < len(ranked):
                    selected.append(ranked[local_rank])
        if budget > 0:
            selected = selected[: int(budget)]
    refinement_stats: dict[str, Any] = {"refinement_repair_enabled": False}
    if refinement_repair:
        from .refinement_retention import repair_retained_representatives

        selected, refinement_stats = repair_retained_representatives(
            ordered, selected, record_info, candidate_rows_by_id, context,
        )
    keep_ids = {ordered[idx].memory_id for idx in selected}
    selected_set = set(selected)
    deleted = [
        idx
        for idx in range(len(ordered))
        if idx not in selected_set
    ]
    sort_score_key = "soft_selection_score" if adaptive_selection else "cluster_score"
    deleted.sort(
        key=lambda idx: (
            int(record_info[ordered[idx].memory_id].get("cluster_quota", 0)) > 0,
            -safe_float(record_info[ordered[idx].memory_id].get(sort_score_key), 0.0),
            -ordered[idx].order,
            ordered[idx].memory_id,
        )
    )
    final_order = selected + deleted
    meta = policy_metadata(policy)
    decisions: list[dict[str, Any]] = []
    for rank, idx in enumerate(final_order, start=1):
        rec = ordered[idx]
        info = record_info[rec.memory_id]
        keep = rec.memory_id in keep_ids
        if adaptive_selection:
            bucket = str(info.get("selection_bucket") or "")
            if keep and bucket == "reserve":
                reason = f"{policy}_rare_fact_reserve_selected"
            elif keep and bucket == "coverage":
                reason = f"{policy}_coverage_floor_selected"
            elif keep:
                reason = f"{policy}_soft_selection_selected"
            else:
                reason = f"{policy}_below_soft_selection"
        elif keep and info.get("refinement_replaces"):
            reason = f"{policy}_refinement_representative"
        elif info.get("refinement_replaced_by"):
            reason = f"{policy}_replaced_by_complete_fact"
        elif keep:
            reason = f"{policy}_within_cluster_quota"
        elif info.get("cluster_quota", 0) <= 0:
            reason = f"{policy}_cluster_over_budget"
        elif info.get("update_suppressed"):
            reason = f"{policy}_update_suppressed_below_quota"
        elif info.get("duplicate_suppressed"):
            reason = f"{policy}_duplicate_suppressed_below_quota"
        else:
            reason = f"{policy}_below_cluster_quota"
        obj = _decision_base(
            method,
            rec,
            rank,
            keep,
            safe_float(info.get("refinement_retention_score"), safe_float(info.get(sort_score_key), safe_float(info.get("cluster_score"), 0.0))),
            reason,
        )
        obj.update(meta)
        obj.update(info)
        obj["baseline_features"] = {
            "info_norm": info["info_score"],
            "recency_norm": info["recency_score"],
            "cluster_centrality_score": info["cluster_centrality_score"],
            "support_score": info["support_score"],
            "cluster_salience": info["cluster_salience"],
            "cluster_priority": info["cluster_priority"],
            "cluster_allocation_score": info["cluster_allocation_score"],
            "duplicate_suppressed": float(bool(info["duplicate_suppressed"])),
            "update_suppressed": float(bool(info["update_suppressed"])),
        }
        if cluster_hawkes:
            obj["baseline_features"].update(
                {
                    "hmem_epm_mu": safe_float(info.get("hmem_epm_mu"), 0.0),
                    "hmem_epm_positive_pressure": safe_float(info.get("hmem_epm_positive_pressure"), 0.0),
                    "hmem_epm_negative_pressure": safe_float(info.get("hmem_epm_negative_pressure"), 0.0),
                    "hmem_epm_relation_excite_prior": safe_float(info.get("hmem_epm_relation_excite_prior"), 0.0),
                    "hmem_epm_score_no_mu": safe_float(info.get("hmem_epm_score_no_mu"), 0.0),
                    "hmem_epm_score_with_mu": safe_float(info.get("hmem_epm_score_with_mu"), 0.0),
                }
            )
        if adaptive_selection:
            obj["baseline_features"].update(
                {
                    "rare_fact_score": safe_float(info.get("rare_fact_score"), 0.0),
                    "soft_hawkes_score": safe_float(info.get("soft_hawkes_score"), 0.0),
                    "soft_selection_score": safe_float(info.get("soft_selection_score"), 0.0),
                    "soft_redundancy_penalty": safe_float(info.get("soft_redundancy_penalty"), 0.0),
                    "soft_cluster_coverage_bonus": safe_float(info.get("soft_cluster_coverage_bonus"), 0.0),
                    "soft_cluster_repeat_penalty": safe_float(info.get("soft_cluster_repeat_penalty"), 0.0),
                }
            )
        decisions.append(obj)

    log = _log_fn(context)
    if log is not None:
        singleton_clusters = [cid for cid, indices in members.items() if len(indices) == 1]
        kept_clusters = {safe_int(d.get("cluster_id")) for d in decisions if bool(d.get("keep"))}
        singleton_kept = sum(1 for cid in singleton_clusters if cid in kept_clusters)
        log(
            "hmem_cluster_manifest",
            {
                "method": method,
                "conversation_id": str(context.get("conversation_id", "")),
                "policy": policy,
                "feature_schema": CLUSTER_POLICY_SCHEMA,
                "memory_budget": budget,
                "source_memory_count": len(ordered),
                "cluster_count": len(members),
                "retained_cluster_count": len(kept_clusters),
                "cluster_coverage_rate": len(kept_clusters) / max(1, len(members)),
                "singleton_cluster_count": len(singleton_clusters),
                "singleton_kept_count": singleton_kept,
                "singleton_kept_rate": singleton_kept / max(1, len(singleton_clusters)),
                "cluster_over_budget": cluster_over_budget,
                "distance_threshold": distance_threshold,
                "max_cluster_size": max_cluster_size,
                "support_threshold": support_threshold,
                "duplicate_threshold": safe_float(context.get("cluster_duplicate_threshold"), DEFAULT_DUPLICATE_THRESHOLD),
                "update_threshold": safe_float(context.get("cluster_update_threshold"), DEFAULT_UPDATE_THRESHOLD),
                "duplicate_suppressed_count": len(duplicate_by),
                "update_suppressed_count": len(update_by),
                "cluster_hawkes_enabled": cluster_hawkes,
                "cluster_hawkes_relation_scope": "same_cluster_causal" if cluster_hawkes else "",
                "adaptive_soft_selection_enabled": adaptive_selection,
                "clustering_ms": cluster_ms,
                **embedding_stats,
                **adaptive_cluster_stats,
                **adaptive_selection_stats,
                **refinement_stats,
            },
        )
    return decisions
