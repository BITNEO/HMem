from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .controllers import MemoryRecord
from .external_budget import (
    BudgetRecord,
    NEG_WORDS,
    _decision_base,
    _feature_map,
    _lfu_count_features,
    _memory_id,
    classify_relation_cascade,
    normalize_policy,
    policy_metadata,
    safe_float,
    safe_int,
)
from .direct_nli import diff_stats as direct_nli_diff_stats
from .direct_nli import get_direct_nli_scorer
from .relation_candidates import (
    DEFAULT_ENTITY_WEIGHT,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_SCORE_OFFSET,
    DEFAULT_SCORE_SCALE,
    DEFAULT_SEMANTIC_WEIGHT,
    collect_embedding_hybrid_candidates,
    collect_mem0_search_candidates,
)


LogFn = Callable[[str, dict[str, Any]], None]

EVENT_PRESSURE_MINIMAL_SCHEMA = "hmem_event_pressure_minimal_no_overlap_v1"
HMEM_EMBEDDING_HYBRID_MU_SCHEMA = "hmem_embedding_hybrid_signed_pressure_v4"
OMEGA_SHORT = 0.035
OMEGA_LONG = 0.004
SINGLE_SCALE_OMEGA = 0.012
DEFAULT_MU_FLOOR = 0.02
DEFAULT_MU_SCALE = 0.35
DEFAULT_MU_CAP = 0.50
DEFAULT_MU_FREQ_WEIGHT = 0.35
DEFAULT_MU_SEMANTIC_WEIGHT = 0.35
DEFAULT_MU_INFO_WEIGHT = 0.20
DEFAULT_MU_RECENCY_WEIGHT = 0.10
SIGNED_MU_FLOOR = 0.005
SIGNED_MU_SCALE = 0.10
SIGNED_MU_CAP = 0.16
SIGNED_EXCITE_PRIOR_SCALE = 1.20
SIGNED_EXCITE_PRIOR_CAP = 1.60
SIGNED_POSITIVE_EVENT_SCALE = 0.18
SIGNED_POSITIVE_SELF_SCALE = 0.06
SIGNED_NEGATIVE_EVENT_SCALE = 0.42
SIGNED_DUPLICATE_NEGATIVE_SCALE = 0.55
SIGNED_SCORE_BASE_WEIGHT = 0.25
SIGNED_SCORE_POSITIVE_WEIGHT = 0.90
SIGNED_SCORE_NEGATIVE_WEIGHT = 1.15
SIGNED_NEGATIVE_RESCUE_WEIGHT = 0.55

SIGNED_UPDATE_CUE = re.compile(
    r"\b(no longer|changed (?:from|to)|switched (?:from|to)|replaced|corrected|cancelled|updated|"
    r"actually|previously|used to|now (?:uses|has|prefers|works|lives|plans|wants))\b",
    re.I,
)

EMBEDDING_HYBRID_POLICIES = {
    "hmem_embedding_hybrid",
    "hmem_embedding_hybrid_mu",
    "hmem_embedding_hybrid_mu_only",
    "hmem_embedding_hybrid_mu_no_inhibit",
    "hmem_embedding_hybrid_mu_no_excite",
    "hmem_embedding_hybrid_mu_no_edges",
    "hmem_embedding_hybrid_mu_single_scale",
    "hmem_embedding_hybrid_mu_prior_only",
    "hmem_embedding_hybrid_mu_event_only",
    "hmem_embedding_hybrid_mu_direct_nli_raw",
    "hmem_embedding_hybrid_mu_direct_nli_calibrated",
    "hmem_cluster_hawkes_mu",
    "hmem_cluster_hawkes_mu_adaptive_reserve",
    "hmem_cluster_hawkes_mu_only",
    "hmem_cluster_hawkes_mu_no_inhibit",
    "hmem_cluster_hawkes_mu_no_excite",
    "hmem_cluster_hawkes_mu_no_edges",
}
MU_POLICIES = {
    "hmem_event_pressure_minimal_mu",
    "hmem_embedding_hybrid_mu",
    "hmem_embedding_hybrid_mu_only",
    "hmem_embedding_hybrid_mu_no_inhibit",
    "hmem_embedding_hybrid_mu_no_excite",
    "hmem_embedding_hybrid_mu_no_edges",
    "hmem_embedding_hybrid_mu_single_scale",
    "hmem_embedding_hybrid_mu_prior_only",
    "hmem_embedding_hybrid_mu_event_only",
    "hmem_embedding_hybrid_mu_direct_nli_raw",
    "hmem_embedding_hybrid_mu_direct_nli_calibrated",
    "hmem_cluster_hawkes_mu",
    "hmem_cluster_hawkes_mu_adaptive_reserve",
    "hmem_cluster_hawkes_mu_only",
    "hmem_cluster_hawkes_mu_no_inhibit",
    "hmem_cluster_hawkes_mu_no_excite",
    "hmem_cluster_hawkes_mu_no_edges",
}
MU_ONLY_POLICIES = {"hmem_embedding_hybrid_mu_only", "hmem_cluster_hawkes_mu_only"}
NO_INHIBIT_POLICIES = {
    "hmem_embedding_hybrid_mu_no_inhibit",
    "hmem_cluster_hawkes_mu",
    "hmem_cluster_hawkes_mu_adaptive_reserve",
    "hmem_cluster_hawkes_mu_no_inhibit",
}
NO_EXCITE_POLICIES = {"hmem_embedding_hybrid_mu_no_excite", "hmem_cluster_hawkes_mu_no_excite"}
NO_EDGES_POLICIES = {"hmem_embedding_hybrid_mu_no_edges", "hmem_cluster_hawkes_mu_no_edges"}
SINGLE_SCALE_POLICIES = {"hmem_embedding_hybrid_mu_single_scale"}
PRIOR_ONLY_POLICIES = {"hmem_embedding_hybrid_mu_prior_only"}
EVENT_ONLY_POLICIES = {"hmem_embedding_hybrid_mu_event_only"}
DIRECT_NLI_RAW_POLICIES = {"hmem_embedding_hybrid_mu_direct_nli_raw"}
DIRECT_NLI_CALIBRATED_POLICIES = {"hmem_embedding_hybrid_mu_direct_nli_calibrated"}
DIRECT_NLI_POLICIES = DIRECT_NLI_RAW_POLICIES | DIRECT_NLI_CALIBRATED_POLICIES
SIGNED_PRESSURE_POLICIES = set(EMBEDDING_HYBRID_POLICIES)


def _clip(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(value)))


def _as_memory_record(rec: BudgetRecord, *, created_at: int | None = None) -> MemoryRecord:
    return MemoryRecord(
        memory_id=rec.memory_id,
        text=rec.memory_text,
        conversation_id=rec.conversation_id,
        session_id=rec.session_id,
        turn_id=rec.turn_id,
        evidence_id=rec.evidence_id,
        created_at=rec.created_at_index if created_at is None else int(created_at),
        metadata=rec.metadata,
    )


def _extract_search_rows(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, dict):
        return list(result.get("results", []) or [])
    return []


def _mu_config(context: dict[str, Any]) -> dict[str, float]:
    return {
        "mu_floor": safe_float(context.get("hmem_mu_floor"), DEFAULT_MU_FLOOR),
        "mu_scale": safe_float(context.get("hmem_mu_scale"), DEFAULT_MU_SCALE),
        "mu_cap": safe_float(context.get("hmem_mu_cap"), DEFAULT_MU_CAP),
        "mu_freq_weight": safe_float(context.get("hmem_mu_freq_weight"), DEFAULT_MU_FREQ_WEIGHT),
        "mu_semantic_weight": safe_float(context.get("hmem_mu_semantic_weight"), DEFAULT_MU_SEMANTIC_WEIGHT),
        "mu_info_weight": safe_float(context.get("hmem_mu_info_weight"), DEFAULT_MU_INFO_WEIGHT),
        "mu_recency_weight": safe_float(context.get("hmem_mu_recency_weight"), DEFAULT_MU_RECENCY_WEIGHT),
    }


def _log1p_norm(value: float, max_value: float) -> float:
    if max_value <= 0.0:
        return 0.0
    return _clip(math.log1p(max(0.0, value)) / math.log1p(max_value), 0.0, 1.0)


def _build_mu_surface(
    records: list[BudgetRecord],
    context: dict[str, Any],
    candidate_rows_by_id: dict[str, list[dict[str, Any]]],
    relation_top_m: int,
    relation_candidate_backend: str,
    *,
    signed_pressure: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """Compute legal pre-QA base intensities for mu-enabled minimal policies."""

    cfg = _mu_config(context)
    disable_relation_prior = bool(context.get("hmem_signed_disable_relation_excite_prior", False))
    base_features = _feature_map(records, feature_names={"info_norm", "recency_norm"})
    lfu_features, _ = _lfu_count_features(records, context)
    by_id = {rec.memory_id: rec for rec in records}
    order_key = {
        rec.memory_id: (rec.created_at_index, rec.result_index, rec.memory_id)
        for rec in records
    }

    observed_by_id = {
        rec.memory_id: max(0.0, float(lfu_features.get(rec.memory_id, {}).get("lfu_observed_frequency", 0.0) or 0.0))
        for rec in records
    }
    max_observed = max(observed_by_id.values(), default=0.0)

    semantic_support: dict[str, float] = {rec.memory_id: 0.0 for rec in records}
    top_m = max(0, int(relation_top_m))
    for new_rec in records:
        new_key = order_key[new_rec.memory_id]
        for row in candidate_rows_by_id.get(new_rec.memory_id, [])[:top_m]:
            old_id = _memory_id(row)
            if old_id not in by_id or old_id == new_rec.memory_id:
                continue
            if order_key[old_id] >= new_key:
                continue
            sim = safe_float(row.get("calibrated_similarity", row.get("score")), 0.0)
            semantic_support[old_id] = semantic_support.get(old_id, 0.0) + max(0.0, sim)
    max_semantic_support = max(semantic_support.values(), default=0.0)

    positive_weight_sum = sum(
        max(0.0, cfg[name])
        for name in (
            "mu_freq_weight",
            "mu_semantic_weight",
            "mu_info_weight",
            "mu_recency_weight",
        )
    )
    denom = positive_weight_sum if positive_weight_sum > 0.0 else 1.0
    cap = max(0.0, cfg["mu_cap"])
    mu_by_id: dict[str, float] = {}
    mu_features_by_id: dict[str, dict[str, float]] = {}
    for rec in records:
        feat = base_features.get(rec.memory_id, {})
        freq_norm = _log1p_norm(observed_by_id.get(rec.memory_id, 0.0), max_observed)
        semantic_norm = _log1p_norm(semantic_support.get(rec.memory_id, 0.0), max_semantic_support)
        info_norm = _clip(feat.get("info_norm", 0.0), 0.0, 1.0)
        recency_norm = _clip(feat.get("recency_norm", 0.0), 0.0, 1.0)
        if signed_pressure:
            # In the signed-pressure mainline, relation-derived signals must
            # live in the Hawkes excitation channel, not in the exogenous base.
            # Mu is intentionally only a small standalone salience floor.
            mu_raw = _clip(0.75 * info_norm + 0.25 * recency_norm, 0.0, 1.0)
            mu = _clip(SIGNED_MU_FLOOR + SIGNED_MU_SCALE * mu_raw, 0.0, min(cap, SIGNED_MU_CAP))
            relation_excite_prior = (
                0.0
                if disable_relation_prior
                else _clip(
                    SIGNED_EXCITE_PRIOR_SCALE
                    * (0.60 * freq_norm + 0.40 * semantic_norm)
                    * (0.45 + 0.55 * _clip(0.70 * info_norm + 0.30 * recency_norm, 0.0, 1.0)),
                    0.0,
                    SIGNED_EXCITE_PRIOR_CAP,
                )
            )
        else:
            mu_raw = _clip(
                (
                    cfg["mu_freq_weight"] * freq_norm
                    + cfg["mu_semantic_weight"] * semantic_norm
                    + cfg["mu_info_weight"] * info_norm
                    + cfg["mu_recency_weight"] * recency_norm
                )
                / denom,
                0.0,
                1.0,
            )
            mu = _clip(cfg["mu_floor"] + cfg["mu_scale"] * mu_raw, 0.0, cap)
            relation_excite_prior = 0.0
        mu_by_id[rec.memory_id] = mu
        mu_features_by_id[rec.memory_id] = {
            "freq_norm": freq_norm,
            "semantic_support_norm": semantic_norm,
            "info_norm": info_norm,
            "recency_norm": recency_norm,
            "mu_raw": mu_raw,
            "observed_frequency": observed_by_id.get(rec.memory_id, 0.0),
            "semantic_support_sum": semantic_support.get(rec.memory_id, 0.0),
            "relation_excite_prior": relation_excite_prior,
        }

    mu_values = list(mu_by_id.values())
    candidate_source = (
        "causal_embedding_hybrid_candidates"
        if relation_candidate_backend == "embedding_hybrid"
        else "mem0_search_candidates"
    )
    manifest = {
        "base_intensity_enabled": True,
        "mu_feature_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA,
        **cfg,
        "mu_min": min(mu_values) if mu_values else 0.0,
        "mu_mean": sum(mu_values) / len(mu_values) if mu_values else 0.0,
        "mu_max": max(mu_values) if mu_values else 0.0,
        "mu_nonzero_count": sum(1 for value in mu_values if value > 0.0),
        "mu_feature_sources": f"lfu_preqa_trace;{candidate_source};token_length;recency",
        "signed_pressure_v4": bool(signed_pressure),
        "signed_pressure_version": "v4" if signed_pressure else "",
        "signed_relation_support_in_mu": not bool(signed_pressure),
        "signed_excite_prior_scale": SIGNED_EXCITE_PRIOR_SCALE if signed_pressure else 0.0,
        "signed_excite_prior_cap": SIGNED_EXCITE_PRIOR_CAP if signed_pressure else 0.0,
    }
    return mu_by_id, mu_features_by_id, manifest


@dataclass
class _MinimalPressureState:
    memory_id: str
    created_at: int
    last_t: int
    mu: float = 0.0
    mu_features: dict[str, float] = field(default_factory=dict)
    p_prior: float = 0.0
    n_prior: float = 0.0
    p_short: float = 0.0
    p_long: float = 0.0
    n_short: float = 0.0
    n_long: float = 0.0
    duplicate_of: str = ""
    contradicted_by: str = ""
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "reinforce": 0,
            "duplicate": 0,
            "contradict": 0,
            "unrelated": 0,
            "positive_events": 0,
            "negative_events": 0,
        }
    )


class _MinimalEventPressureController:
    """Minimal signed relation-pressure controller with fixed two-scale decay."""

    def __init__(
        self,
        *,
        policy_variant: str = "hmem_event_pressure_minimal",
        ablation_variant: str = "full",
        use_mu: bool = False,
        mu_by_id: dict[str, float] | None = None,
        mu_features_by_id: dict[str, dict[str, float]] | None = None,
        mu_manifest: dict[str, Any] | None = None,
        disable_positive: bool = False,
        disable_negative: bool = False,
        mu_only: bool = False,
        single_scale: bool = False,
        signed_pressure: bool = False,
    ) -> None:
        self.policy_variant = policy_variant
        self.ablation_variant = ablation_variant
        self.single_scale = bool(single_scale)
        self.omega_short = SINGLE_SCALE_OMEGA if self.single_scale else OMEGA_SHORT
        self.omega_long = SINGLE_SCALE_OMEGA if self.single_scale else OMEGA_LONG
        self.signed_pressure = bool(signed_pressure)
        self.use_mu = bool(use_mu)
        self.disable_positive = bool(disable_positive)
        self.disable_negative = bool(disable_negative)
        self.mu_only = bool(mu_only)
        self.mu_by_id = mu_by_id or {}
        self.mu_features_by_id = mu_features_by_id or {}
        self.mu_manifest = mu_manifest or {}
        self.states: dict[str, _MinimalPressureState] = {}
        self.total_pairs = 0
        self.relation_counts: dict[str, int] = {
            "reinforce": 0,
            "duplicate": 0,
            "contradict": 0,
            "unrelated": 0,
        }

    def state(self, rec: MemoryRecord) -> _MinimalPressureState:
        return self.states.setdefault(
            rec.memory_id,
            _MinimalPressureState(
                memory_id=rec.memory_id,
                created_at=rec.created_at,
                last_t=rec.created_at,
                mu=float(self.mu_by_id.get(rec.memory_id, 0.0)) if self.use_mu else 0.0,
                mu_features=dict(self.mu_features_by_id.get(rec.memory_id, {})) if self.use_mu else {},
                p_prior=(
                    0.0
                    if (self.disable_positive or self.mu_only)
                    else float(self.mu_features_by_id.get(rec.memory_id, {}).get("relation_excite_prior", 0.0) or 0.0)
                ),
            ),
        )

    def _decay(self, state: _MinimalPressureState, now: int) -> None:
        dt = max(0, int(now) - int(state.last_t))
        if dt <= 0:
            state.last_t = max(state.last_t, int(now))
            return
        short_decay = math.exp(-self.omega_short * dt)
        long_decay = math.exp(-self.omega_long * dt)
        state.p_short *= short_decay
        state.p_long *= long_decay
        state.n_short *= short_decay
        state.n_long *= long_decay
        state.last_t = int(now)

    def pressure(self, state: _MinimalPressureState, now: int) -> tuple[float, float, float, float, float]:
        self._decay(state, now)
        positive = 0.0 if self.mu_only else state.p_prior + state.p_short + state.p_long
        negative = 0.0 if self.mu_only else state.n_prior + state.n_short + state.n_long
        mu = state.mu if self.use_mu else 0.0
        if self.signed_pressure:
            negative_for_score = negative * (1.0 - SIGNED_NEGATIVE_RESCUE_WEIGHT * math.tanh(positive))
            score_no_mu = (
                SIGNED_SCORE_POSITIVE_WEIGHT * math.tanh(positive)
                - SIGNED_SCORE_NEGATIVE_WEIGHT * math.tanh(negative_for_score)
            )
            score = (
                SIGNED_SCORE_BASE_WEIGHT * math.tanh(mu)
                + SIGNED_SCORE_POSITIVE_WEIGHT * math.tanh(positive)
                - SIGNED_SCORE_NEGATIVE_WEIGHT * math.tanh(negative_for_score)
            )
            if self.mu_only:
                score = SIGNED_SCORE_BASE_WEIGHT * math.tanh(mu)
        else:
            score_no_mu = math.tanh(positive) - math.tanh(negative)
            score = math.tanh(mu + positive) - math.tanh(negative)
        return score, positive, negative, mu, score_no_mu

    def _add_positive(self, state: _MinimalPressureState, now: int, amount: float) -> None:
        if self.disable_positive or self.mu_only:
            return
        self._decay(state, now)
        value = _clip(amount, 0.0, 1.0)
        state.counts["positive_events"] = state.counts.get("positive_events", 0) + 1
        if self.signed_pressure:
            atten = 1.0 / math.sqrt(float(state.counts["positive_events"]))
            state.p_short += 0.35 * value * atten
            state.p_long += 0.65 * value * atten
        else:
            state.p_short += 0.5 * value
            state.p_long += 0.5 * value

    def _add_negative(self, state: _MinimalPressureState, now: int, amount: float) -> None:
        if self.disable_negative or self.mu_only:
            return
        self._decay(state, now)
        value = _clip(amount, 0.0, 1.0)
        state.counts["negative_events"] = state.counts.get("negative_events", 0) + 1
        if self.signed_pressure:
            atten = 1.0 / math.sqrt(float(state.counts["negative_events"]))
            state.n_short += 0.45 * value * atten
            state.n_long += 0.55 * value * atten
        else:
            state.n_short += 0.5 * value
            state.n_long += 0.5 * value

    def observe_relation(
        self,
        new: MemoryRecord,
        old: MemoryRecord,
        relation: str,
        confidence: float,
        now: int,
        duplicate_keep: str = "old",
        duplicate_suppression_gate: float = 0.0,
    ) -> tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float], float]:
        new_state = self.state(new)
        old_state = self.state(old)
        before = self.pressure(old_state, now)
        relation = relation if relation in self.relation_counts else "unrelated"
        amount = _clip(confidence, 0.0, 1.0)

        self.total_pairs += 1
        self.relation_counts[relation] += 1
        old_state.counts[relation] = old_state.counts.get(relation, 0) + 1

        if relation == "reinforce":
            self._add_positive(old_state, now, amount)
            if self.signed_pressure:
                self._add_positive(new_state, now, SIGNED_POSITIVE_SELF_SCALE * amount)
        elif relation == "duplicate":
            if self.signed_pressure and self.disable_positive:
                new_state.duplicate_of = old.memory_id
                self.pressure(new_state, now)
                after = self.pressure(old_state, now)
                return before, after, amount
            if self.signed_pressure and duplicate_keep == "new":
                self._add_positive(new_state, now, amount)
                neg_gate = _clip(duplicate_suppression_gate, 0.0, 1.0)
                self._add_negative(old_state, now, SIGNED_DUPLICATE_NEGATIVE_SCALE * math.sqrt(amount) * neg_gate)
                old_state.duplicate_of = new.memory_id
            else:
                self._add_positive(old_state, now, amount)
                if self.signed_pressure:
                    neg_gate = _clip(duplicate_suppression_gate, 0.0, 1.0)
                    self._add_negative(new_state, now, SIGNED_DUPLICATE_NEGATIVE_SCALE * math.sqrt(amount) * neg_gate)
                else:
                    self._add_negative(new_state, now, amount)
                new_state.duplicate_of = old.memory_id
        elif relation == "contradict":
            self._add_negative(old_state, now, amount)
            self._add_positive(new_state, now, amount)
            old_state.contradicted_by = new.memory_id

        self.pressure(new_state, now)
        after = self.pressure(old_state, now)
        return before, after, amount

    def ranking_score_name(self) -> str:
        if self.mu_only:
            return "minimal_mu_only_score"
        return "minimal_signed_pressure_score_with_mu" if self.use_mu else "minimal_signed_pressure_score"

    def manifest(self) -> dict[str, Any]:
        return {
            "policy_variant": self.policy_variant,
            "ablation_variant": self.ablation_variant,
            "feature_schema": EVENT_PRESSURE_MINIMAL_SCHEMA,
            "ranking_score": self.ranking_score_name(),
            "omega_short": self.omega_short,
            "omega_long": self.omega_long,
            "omega": SINGLE_SCALE_OMEGA if self.single_scale else "",
            "kernel_mixture": "single_rate" if self.single_scale else "equal_short_long",
            "event_strength": "relation_confidence_only",
            "routing": "unit_signed_relation_routing",
            "base_intensity_enabled": self.use_mu,
            "disable_positive_channel": self.disable_positive,
            "disable_negative_channel": self.disable_negative,
            "mu_only": self.mu_only,
            "single_scale": self.single_scale,
            "signed_pressure_v4": self.signed_pressure,
            "signed_pressure_version": "v4" if self.signed_pressure else "",
            "signed_score_base_weight": SIGNED_SCORE_BASE_WEIGHT if self.signed_pressure else "",
            "signed_score_positive_weight": SIGNED_SCORE_POSITIVE_WEIGHT if self.signed_pressure else "",
            "signed_score_negative_weight": SIGNED_SCORE_NEGATIVE_WEIGHT if self.signed_pressure else "",
            "signed_negative_rescue_weight": SIGNED_NEGATIVE_RESCUE_WEIGHT if self.signed_pressure else "",
            "signed_negative_event_scale": SIGNED_NEGATIVE_EVENT_SCALE if self.signed_pressure else "",
            "signed_duplicate_negative_scale": SIGNED_DUPLICATE_NEGATIVE_SCALE if self.signed_pressure else "",
            "total_pairs": self.total_pairs,
            "counts": dict(self.relation_counts),
            **(self.mu_manifest if self.use_mu else {"mu_feature_schema": "", "mu_min": 0.0, "mu_mean": 0.0, "mu_max": 0.0}),
        }


def _signed_record_quality(rec: BudgetRecord, features: dict[str, float]) -> float:
    text = str(rec.memory_text)
    info = _clip(features.get("info_norm", 0.0), 0.0, 1.0)
    recency = _clip(features.get("recency_norm", 0.0), 0.0, 1.0)
    support = _clip(features.get("relation_excite_prior", 0.0) / max(SIGNED_EXCITE_PRIOR_CAP, 1e-9), 0.0, 1.0)
    entityish = 1.0 if any(ch.isdigit() for ch in text) or any(ch.isupper() for ch in text[:80]) else 0.0
    return _clip(0.45 * info + 0.20 * recency + 0.25 * support + 0.10 * entityish, 0.0, 1.0)


def _signed_has_update_cue(text: str) -> bool:
    """High-precision stale/correction cue for signed inhibition."""

    return bool(SIGNED_UPDATE_CUE.search(text))


def _signed_relation_event(
    *,
    new_rec: BudgetRecord,
    old_rec: BudgetRecord,
    row: dict[str, Any],
    relobj: dict[str, Any],
    new_features: dict[str, float],
    old_features: dict[str, float],
) -> tuple[str, float, str, dict[str, float]]:
    """Refine candidate relations using lexical and entity overlap.

    For signed variants, duplicate pressure is assigned to the lower-quality record.
    """

    base_relation = str(relobj.get("final_relation") or "unrelated")
    base_conf = _clip(safe_float(relobj.get("final_confidence"), 0.0), 0.0, 1.0)
    sim = _clip(safe_float(row.get("calibrated_similarity", row.get("score")), 0.0), 0.0, 1.0)
    semantic = _clip(safe_float(row.get("semantic_cosine"), sim), -1.0, 1.0)
    lexical = _clip(safe_float(row.get("lexical_overlap"), 0.0), 0.0, 1.0)
    entity = _clip(safe_float(row.get("entity_overlap"), 0.0), 0.0, 1.0)
    rerank = _clip(safe_float(row.get("rerank_score"), sim), 0.0, 1.0)
    evidence_gate = _clip(0.45 * rerank + 0.25 * sim + 0.20 * entity + 0.10 * lexical, 0.0, 1.0)
    has_update = _signed_has_update_cue(new_rec.memory_text) or bool(NEG_WORDS.search(new_rec.memory_text))
    shared_anchor = entity >= 0.25 or lexical >= 0.18
    relation = base_relation
    duplicate_keep = "old"
    duplicate_suppression_gate = 0.0
    new_q = _signed_record_quality(new_rec, new_features)
    old_q = _signed_record_quality(old_rec, old_features)

    strong_duplicate = sim >= 0.90 and (lexical >= 0.30 or entity >= 0.45)
    strong_reinforce = (sim >= 0.72 and shared_anchor) or rerank >= 0.62
    strong_contradict = has_update and sim >= 0.70 and (entity >= 0.35 or lexical >= 0.28)

    if base_relation == "contradict":
        relation = "contradict" if strong_contradict else "unrelated"
    elif base_relation == "duplicate":
        if strong_duplicate:
            relation = "duplicate"
        elif strong_reinforce:
            relation = "reinforce"
        else:
            relation = "unrelated"
    elif base_relation == "reinforce":
        relation = "reinforce" if strong_reinforce else "unrelated"
    elif strong_contradict:
        relation = "contradict"
    elif strong_duplicate:
        relation = "duplicate"
    elif strong_reinforce:
        relation = "reinforce"
    else:
        relation = "unrelated"

    if relation == "duplicate":
        quality_delta = new_q - old_q
        duplicate_keep = "new" if quality_delta > 0.03 else "old"
        duplicate_suppression_gate = _clip((abs(quality_delta) - 0.03) / 0.17, 0.0, 1.0)

    if relation == "unrelated":
        amount = 0.0
    elif relation == "contradict":
        amount = SIGNED_NEGATIVE_EVENT_SCALE * base_conf * _clip(0.60 + 0.40 * evidence_gate, 0.0, 1.0)
    elif relation == "duplicate":
        amount = (
            SIGNED_POSITIVE_EVENT_SCALE
            * base_conf
            * _clip(0.55 + 0.45 * evidence_gate, 0.0, 1.0)
            * _clip(0.65 + 0.35 * max(new_q, old_q), 0.0, 1.0)
        )
    else:
        amount = (
            SIGNED_POSITIVE_EVENT_SCALE
            * base_conf
            * _clip(0.45 + 0.55 * evidence_gate, 0.0, 1.0)
            * _clip(0.55 + 0.45 * old_q, 0.0, 1.0)
        )

    diagnostics = {
        "signed_calibrated_similarity": sim,
        "signed_semantic_cosine": semantic,
        "signed_lexical_overlap": lexical,
        "signed_entity_overlap": entity,
        "signed_rerank_score": rerank,
        "signed_evidence_gate": evidence_gate,
        "signed_base_confidence": base_conf,
        "signed_strong_duplicate": float(strong_duplicate),
        "signed_strong_reinforce": float(strong_reinforce),
        "signed_strong_contradict": float(strong_contradict),
        "signed_duplicate_keep_new": 1.0 if duplicate_keep == "new" else 0.0,
        "signed_duplicate_suppression_gate": duplicate_suppression_gate,
        "signed_has_update_cue": float(has_update),
        "signed_new_quality": new_q,
        "signed_old_quality": old_q,
    }
    return relation, _clip(amount, 0.0, 1.0), duplicate_keep, diagnostics


def build_event_pressure_minimal_surface(
    method: str,
    records: list[BudgetRecord],
    budget: int,
    context: dict[str, Any],
    *,
    emit_logs: bool = True,
) -> dict[str, Any]:
    memory = context.get("memory")
    if memory is None:
        raise ValueError("H-Mem minimal event-pressure ranking requires context['memory']")
    filters = dict(context.get("filters") or {})
    relation_top_m = safe_int(context.get("relation_top_m"), 8)
    relation_search_top_k = safe_int(context.get("relation_search_top_k"), 80)
    use_llm_relation_judge = bool(context.get("use_llm_relation_judge", False))
    llm_relation_client = context.get("llm_relation_client")
    relation_judge_max_tokens = safe_int(context.get("relation_judge_max_tokens"), 128)
    log_fn: LogFn | None = context.get("log") if emit_logs else None
    conversation_id = str(context.get("conversation_id", ""))
    relation_candidate_backend = str(context.get("relation_candidate_backend") or "mem0_search")
    policy = normalize_policy(method)
    signed_pressure = policy in SIGNED_PRESSURE_POLICIES
    use_mu = policy in MU_POLICIES
    mu_only = policy in MU_ONLY_POLICIES
    no_edges = policy in NO_EDGES_POLICIES
    prior_only = policy in PRIOR_ONLY_POLICIES
    event_only = policy in EVENT_ONLY_POLICIES
    disable_positive = policy in NO_EXCITE_POLICIES
    disable_negative = policy in NO_INHIBIT_POLICIES
    single_scale = policy in SINGLE_SCALE_POLICIES
    relation_classifier_mode = "cascade"
    if policy in DIRECT_NLI_RAW_POLICIES:
        relation_classifier_mode = "direct_nli_raw"
    elif policy in DIRECT_NLI_CALIBRATED_POLICIES:
        relation_classifier_mode = "direct_nli_calibrated"
    signed_relation_calibration_enabled = signed_pressure and relation_classifier_mode != "direct_nli_raw"
    direct_nli_scorer = get_direct_nli_scorer(context) if policy in DIRECT_NLI_POLICIES else None
    direct_nli_stats_before = direct_nli_scorer.stats() if direct_nli_scorer is not None else {}
    if policy in EMBEDDING_HYBRID_POLICIES:
        relation_candidate_backend = "embedding_hybrid"
    elif policy == "hmem_event_pressure_minimal_mu":
        relation_candidate_backend = "mem0_search"
    if relation_candidate_backend not in {"mem0_search", "embedding_hybrid"}:
        raise ValueError(f"Unsupported relation candidate backend: {relation_candidate_backend}")
    precomputed_candidate_rows_by_id = context.get("precomputed_relation_candidate_rows_by_id")
    precomputed_candidate_stats = context.get("precomputed_relation_candidate_stats")
    relation_top_m_configured = relation_top_m
    relation_top_m_effective = 0 if (mu_only or no_edges or prior_only) else relation_top_m_configured
    mu_relation_top_m = 0 if (no_edges or (signed_pressure and mu_only)) else relation_top_m_configured
    mu_context = dict(context)
    if no_edges:
        mu_context["hmem_mu_semantic_weight"] = 0.0
        if signed_pressure:
            mu_context["hmem_signed_disable_relation_excite_prior"] = True
    if event_only:
        mu_context["hmem_signed_disable_relation_excite_prior"] = True

    def log(name: str, obj: dict[str, Any]) -> None:
        if log_fn is not None:
            log_fn(name, obj)

    ordered = sorted(records, key=lambda r: (r.created_at_index, r.result_index, r.memory_id))
    stream_time_by_id = {rec.memory_id: idx for idx, rec in enumerate(ordered)}
    by_id = {r.memory_id: r for r in records}
    mem_records = {
        r.memory_id: _as_memory_record(
            r,
            created_at=stream_time_by_id.get(r.memory_id) if signed_pressure else None,
        )
        for r in records
    }
    signed_feature_map = _feature_map(records, feature_names={"info_norm", "recency_norm"}) if signed_pressure else {}
    skip_relation_candidates = no_edges or (signed_pressure and mu_only)
    if skip_relation_candidates:
        candidate_rows_by_id = {rec.memory_id: [] for rec in ordered}
        candidate_stats = {
            "relation_candidate_backend": "embedding_hybrid",
            "future_memory_access": False,
            "relation_search_calls": 0,
            "embedding_backend": "disabled_mu_only" if signed_pressure and mu_only else "disabled_no_edges",
            "embedding_compute_ms": 0.0,
            "embedding_neighbor_ms": 0.0,
            "embedding_dot_queries": 0,
            "embedding_overfetch_k": 0,
            "embedding_candidate_count": 0,
            "embedding_overfetch_candidate_count": 0,
            "candidate_count": 0,
            "embedding_score_scale": safe_float(context.get("embedding_score_scale"), DEFAULT_SCORE_SCALE),
            "embedding_score_offset": safe_float(context.get("embedding_score_offset"), DEFAULT_SCORE_OFFSET),
            "embedding_rerank_semantic_weight": 0.0,
            "embedding_rerank_lexical_weight": 0.0,
            "embedding_rerank_entity_weight": 0.0,
            "semantic_edges_disabled": True,
            "relation_candidates_disabled_reason": "mu_only" if signed_pressure and mu_only else "no_edges",
        }
    elif isinstance(precomputed_candidate_rows_by_id, dict):
        candidate_rows_by_id = {
            rec.memory_id: [
                dict(row)
                for row in list(precomputed_candidate_rows_by_id.get(rec.memory_id, []) or [])
            ]
            for rec in ordered
        }
        candidate_count = sum(len(rows) for rows in candidate_rows_by_id.values())
        candidate_stats = {
            "relation_candidate_backend": relation_candidate_backend,
            "future_memory_access": False,
            "relation_search_calls": 0,
            "candidate_count": candidate_count,
            "precomputed_relation_candidates": True,
        }
        if isinstance(precomputed_candidate_stats, dict):
            candidate_stats.update(precomputed_candidate_stats)
        candidate_stats["relation_candidate_backend"] = relation_candidate_backend
        candidate_stats["candidate_count"] = safe_int(candidate_stats.get("candidate_count"), candidate_count)
        candidate_stats["precomputed_relation_candidates"] = True
    elif relation_candidate_backend == "embedding_hybrid":
        candidate_rows_by_id, candidate_stats = collect_embedding_hybrid_candidates(
            memory,
            ordered,
            relation_search_top_k=relation_search_top_k,
            embedding_overfetch_k=safe_int(context.get("embedding_overfetch_k"), 0),
            score_scale=safe_float(context.get("embedding_score_scale"), DEFAULT_SCORE_SCALE),
            score_offset=safe_float(context.get("embedding_score_offset"), DEFAULT_SCORE_OFFSET),
            semantic_weight=safe_float(context.get("embedding_rerank_semantic_weight"), DEFAULT_SEMANTIC_WEIGHT),
            lexical_weight=safe_float(context.get("embedding_rerank_lexical_weight"), DEFAULT_LEXICAL_WEIGHT),
            entity_weight=safe_float(context.get("embedding_rerank_entity_weight"), DEFAULT_ENTITY_WEIGHT),
        )
    else:
        candidate_rows_by_id, candidate_stats = collect_mem0_search_candidates(
            memory,
            ordered,
            filters=filters,
            relation_search_top_k=relation_search_top_k,
        )
    relation_search_calls = safe_int(candidate_stats.get("relation_search_calls"), 0)
    if use_mu:
        mu_by_id, mu_features_by_id, mu_manifest = _build_mu_surface(
            records,
            mu_context,
            candidate_rows_by_id,
            mu_relation_top_m,
            relation_candidate_backend,
            signed_pressure=signed_pressure,
        )
    else:
        mu_by_id, mu_features_by_id, mu_manifest = {}, {}, {}
    if signed_pressure and mu_features_by_id:
        signed_feature_map = mu_features_by_id
    controller = _MinimalEventPressureController(
        policy_variant=policy,
        ablation_variant=_minimal_ablation_variant(policy),
        use_mu=use_mu,
        mu_by_id=mu_by_id,
        mu_features_by_id=mu_features_by_id,
        mu_manifest=mu_manifest,
        disable_positive=disable_positive,
        disable_negative=disable_negative,
        mu_only=mu_only,
        single_scale=single_scale,
        signed_pressure=signed_pressure,
    )

    for rec in ordered:
        new_m = mem_records[rec.memory_id]
        controller.state(new_m)
        event_t = stream_time_by_id.get(rec.memory_id, rec.created_at_index) if signed_pressure else rec.created_at_index
        old_candidates: list[tuple[BudgetRecord, MemoryRecord, dict[str, Any], float]] = []
        for row in candidate_rows_by_id.get(rec.memory_id, []):
            old_id = _memory_id(row)
            old_rec = by_id.get(old_id)
            if old_rec is None or old_rec.memory_id == rec.memory_id:
                continue
            if (old_rec.created_at_index, old_rec.result_index, old_rec.memory_id) >= (
                rec.created_at_index,
                rec.result_index,
                rec.memory_id,
            ):
                continue
            old_candidates.append((old_rec, mem_records[old_rec.memory_id], row, float(row.get("score", 0.0) or 0.0)))
        old_candidates = old_candidates[:relation_top_m_effective]

        if direct_nli_scorer is not None:
            relobjs = direct_nli_scorer.classify_pairs(
                [(old_rec.memory_text, rec.memory_text, sim) for old_rec, _old_m, _row, sim in old_candidates]
            )
        else:
            relobjs = [
                classify_relation_cascade(
                    new_text=rec.memory_text,
                    old_text=old_rec.memory_text,
                    similarity=sim,
                    use_llm_relation_judge=use_llm_relation_judge,
                    llm_relation_client=llm_relation_client,
                    relation_judge_max_tokens=relation_judge_max_tokens,
                )
                for old_rec, _old_m, _row, sim in old_candidates
            ]
        for (old_rec, old_m, row, sim), relobj in zip(old_candidates, relobjs):
            relation = str(relobj["final_relation"])
            confidence = float(relobj["final_confidence"])
            duplicate_keep = "old"
            signed_diagnostics: dict[str, float] = {}
            if signed_relation_calibration_enabled:
                relation, confidence, duplicate_keep, signed_diagnostics = _signed_relation_event(
                    new_rec=rec,
                    old_rec=old_rec,
                    row=row,
                    relobj=relobj,
                    new_features=signed_feature_map.get(rec.memory_id, {}),
                    old_features=signed_feature_map.get(old_rec.memory_id, {}),
                )
            before, after, event_confidence = controller.observe_relation(
                new_m,
                old_m,
                relation,
                confidence,
                event_t,
                duplicate_keep=duplicate_keep,
                duplicate_suppression_gate=safe_float(signed_diagnostics.get("signed_duplicate_suppression_gate"), 0.0),
            )
            pair_log = {
                "method": method,
                "conversation_id": conversation_id or rec.conversation_id,
                "new_memory_id": rec.memory_id,
                "old_memory_id": old_rec.memory_id,
                "new_memory_text": rec.memory_text,
                "old_memory_text": old_rec.memory_text,
                "new_created_at_index": rec.created_at_index,
                "old_created_at_index": old_rec.created_at_index,
                "embedding_similarity": sim,
                "semantic_cosine": row.get("semantic_cosine", ""),
                "calibrated_similarity": row.get("calibrated_similarity", sim),
                "lexical_overlap": row.get("lexical_overlap", ""),
                "entity_overlap": row.get("entity_overlap", ""),
                "candidate_rerank_score": row.get("rerank_score", ""),
                "relation_candidate_backend": relation_candidate_backend,
                **{k: v for k, v in relobj.items() if k not in {"llm_usage", "llm_raw_text", "final_relation", "final_confidence"}},
                "event_confidence": event_confidence,
                "legacy_final_relation": relobj.get("final_relation", ""),
                "legacy_final_confidence": relobj.get("final_confidence", ""),
                "final_relation": relation,
                "final_confidence": confidence,
                "relation_classifier_mode": relation_classifier_mode,
                "signed_relation_calibrated": signed_relation_calibration_enabled,
                "signed_duplicate_keep": duplicate_keep,
                **signed_diagnostics,
                "mem0_candidate_raw": row,
            }
            log("relation_pair_logs", pair_log)
            if relobj.get("nli_relation"):
                log("nli_logs", pair_log)
            if relobj.get("llm_relation"):
                log(
                    "relation_judge_logs",
                    {**pair_log, "llm_usage": relobj.get("llm_usage", {}), "llm_raw_text": relobj.get("llm_raw_text", "")},
                )
            if relation == "unrelated":
                continue
            log(
                "hmem_events",
                {
                    "method": method,
                    "conversation_id": conversation_id or rec.conversation_id,
                    "event": relation,
                    "source": rec.memory_id,
                    "target": old_rec.memory_id,
                    "confidence": confidence,
                    "event_confidence": event_confidence,
                    "relation_source": relobj["relation_source"],
                    "legacy_event": relobj.get("final_relation", ""),
                    "relation_classifier_mode": relation_classifier_mode,
                    "signed_relation_calibrated": signed_relation_calibration_enabled,
                    "signed_duplicate_keep": duplicate_keep,
                    **signed_diagnostics,
                    "score_before": before[0],
                    "score_after": after[0],
                    "positive_before": before[1],
                    "positive_after": after[1],
                    "negative_before": before[2],
                    "negative_after": after[2],
                    "hmem_epm_mu": after[3],
                    "hmem_epm_score_no_mu_before": before[4],
                    "hmem_epm_score_no_mu_after": after[4],
                    "hmem_epm_score_with_mu_before": before[0],
                    "hmem_epm_score_with_mu_after": after[0],
                    "ranking_score": controller.ranking_score_name(),
                },
            )
        controller.pressure(controller.state(new_m), event_t)

    now = max((m.created_at for m in mem_records.values()), default=0)
    scores: dict[str, float] = {}
    for rec in records:
        mem_rec = mem_records[rec.memory_id]
        state = controller.state(mem_rec)
        scores[rec.memory_id] = controller.pressure(state, now)[0]

    direct_nli_stats = (
        direct_nli_diff_stats(direct_nli_scorer.stats(), direct_nli_stats_before)
        if direct_nli_scorer is not None
        else {}
    )
    manifest = {
        "method": method,
        "conversation_id": conversation_id,
        "relation_search_calls": relation_search_calls,
        "memory_budget": budget,
        "relation_candidate_backend": relation_candidate_backend,
        "relation_classifier_mode": relation_classifier_mode,
        "signed_relation_calibration_enabled": signed_relation_calibration_enabled,
        **candidate_stats,
        **controller.manifest(),
        **direct_nli_stats,
        "relation_top_m_configured": relation_top_m_configured,
        "relation_top_m_effective": relation_top_m_effective,
        "mu_relation_top_m": mu_relation_top_m,
        "relation_search_top_k_configured": relation_search_top_k,
        "relation_search_top_k_effective": 0 if no_edges else relation_search_top_k,
        "semantic_edges_disabled": no_edges,
        "stream_time_normalized": signed_pressure,
        "stream_time_units": "memory_sequence_index" if signed_pressure else "created_at_index",
    }
    log("hmem_event_pressure_minimal_manifest", manifest)
    return {
        "controller": controller,
        "mem_records": mem_records,
        "scores": scores,
        "manifest": manifest,
    }


def _minimal_policy_variant(policy: str, relation_candidate_backend: str, use_mu: bool) -> str:
    if policy.startswith("hmem_embedding_hybrid"):
        suffix = policy.removeprefix("hmem_embedding_hybrid")
        return "hmem_event_pressure_minimal_embedding_hybrid" + suffix
    if policy.startswith("hmem_cluster_hawkes"):
        suffix = policy.removeprefix("hmem_cluster_hawkes")
        return "hmem_event_pressure_minimal_cluster_embedding_hybrid" + suffix
    if use_mu:
        return "hmem_event_pressure_minimal_mu"
    return "hmem_event_pressure_minimal"


def _minimal_ablation_variant(policy: str) -> str:
    if policy.startswith("hmem_embedding_hybrid_mu_"):
        return policy.removeprefix("hmem_embedding_hybrid_mu_")
    if policy == "hmem_embedding_hybrid_mu":
        return "full"
    if policy.startswith("hmem_cluster_hawkes_mu_"):
        return policy.removeprefix("hmem_cluster_hawkes_mu_")
    if policy == "hmem_cluster_hawkes_mu":
        return "full"
    if policy.endswith("_mu"):
        return "full"
    return "no_mu"


def rank_event_pressure_minimal_records(
    method: str,
    records: list[BudgetRecord],
    budget: int,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    surface = build_event_pressure_minimal_surface(method, records, budget, context, emit_logs=True)
    controller: _MinimalEventPressureController = surface["controller"]
    mem_records: dict[str, MemoryRecord] = surface["mem_records"]
    scores: dict[str, float] = surface["scores"]
    manifest: dict[str, Any] = surface.get("manifest", {}) if isinstance(surface.get("manifest"), dict) else {}
    relation_candidate_backend = str(manifest.get("relation_candidate_backend") or context.get("relation_candidate_backend") or "mem0_search")
    policy = normalize_policy(method)
    relation_classifier_mode = str(manifest.get("relation_classifier_mode") or "cascade")
    if policy in DIRECT_NLI_RAW_POLICIES:
        relation_classifier = "direct_hf_nli_raw_event_pressure_minimal_embedding_hybrid_mu"
    elif policy in DIRECT_NLI_CALIBRATED_POLICIES:
        relation_classifier = "direct_hf_nli_calibrated_event_pressure_minimal_embedding_hybrid_mu"
    elif relation_candidate_backend == "embedding_hybrid" and policy.startswith("hmem_embedding_hybrid"):
        relation_classifier = "legacy_cascade_event_pressure_minimal_embedding_hybrid" + policy.removeprefix("hmem_embedding_hybrid")
    elif relation_candidate_backend == "embedding_hybrid":
        relation_classifier = "legacy_cascade_event_pressure_minimal_embedding_hybrid"
    elif policy == "hmem_event_pressure_minimal_mu":
        relation_classifier = "legacy_cascade_event_pressure_minimal_mu"
    else:
        relation_classifier = "legacy_cascade_event_pressure_minimal"
    if not records:
        return []

    scored: list[tuple[float, int, str, BudgetRecord, MemoryRecord]] = []
    for rec in records:
        mem_rec = mem_records[rec.memory_id]
        scored.append((float(scores.get(rec.memory_id, 0.0)), rec.order, rec.memory_id, rec, mem_rec))
    ordered_scored = sorted(scored, key=lambda x: (-x[0], -x[1], x[2]))
    keep_all = budget <= 0
    keep_ids = {rec.memory_id for _, _, _, rec, _ in (ordered_scored if keep_all else ordered_scored[:budget])}
    use_llm_relation_judge = bool(context.get("use_llm_relation_judge", False))

    decisions: list[dict[str, Any]] = []
    for rank, (keep_score, _, _, rec, mem_rec) in enumerate(ordered_scored, start=1):
        keep = rec.memory_id in keep_ids
        state = controller.state(mem_rec)
        score, positive, negative, _, score_no_mu = controller.pressure(state, mem_rec.created_at)
        mu_features = state.mu_features
        use_mu = controller.use_mu
        obj = _decision_base(
            method,
            rec,
            rank,
            keep,
            keep_score,
            "hmem_event_pressure_minimal_top_budget_score" if keep else "hmem_event_pressure_minimal_below_budget_score",
        )
        obj.update(
            {
                **policy_metadata(method),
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
                "use_llm_relation_judge": use_llm_relation_judge,
                "learned_policy_variant": _minimal_policy_variant(policy, relation_candidate_backend, use_mu),
                "hmem_ranking_score": controller.ranking_score_name(),
            }
        )
        decisions.append(obj)
    return decisions
