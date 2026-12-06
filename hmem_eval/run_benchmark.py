#!/usr/bin/env python3
"""Apply H-Mem to a copy of the source Mem0 store, then evaluate retrieval and QA."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from . import METHOD, cached_qa, prepare_mem0 as base
from hmem_eval.external_budget import load_records_from_memory, policy_metadata, rank_records
from hmem_eval.mem0_host import build_mem0_config, import_official_memory, mem0_commit, mem0_package_version, redacted_mem0_config


SOURCE_METHOD = "mem0_official"


POLICY_LABEL = {METHOD: "H-Mem-AdaptiveReserve"}

NON_PROXY_POLICIES = frozenset(POLICY_LABEL)

RELATION_JUDGE_POLICIES = NON_PROXY_POLICIES

HMEM_RELATION_POLICIES = NON_PROXY_POLICIES

MU_POLICIES = NON_PROXY_POLICIES
DIRECT_NLI_POLICIES: frozenset[str] = frozenset()

HMEM_EMBEDDING_HYBRID_MU_SCHEMA = "hmem_embedding_hybrid_signed_pressure_v4"
QUERY_INTENT_GATE_SCHEMA = "query_intent_excitation_gate_v1"
SIGNED_V4_RERANK_POLICIES = {
    "hmem_embedding_hybrid_mu",
    "hmem_embedding_hybrid_mu_only",
    "hmem_embedding_hybrid_mu_no_excite",
    "hmem_embedding_hybrid_mu_no_inhibit",
    "hmem_embedding_hybrid_mu_single_scale",
    "hmem_embedding_hybrid_mu_prior_only",
    "hmem_embedding_hybrid_mu_event_only",
    "hmem_embedding_hybrid_mu_direct_nli_raw",
    "hmem_embedding_hybrid_mu_direct_nli_calibrated",
    "hmem_cluster_hawkes_mu",
    "hmem_cluster_hawkes_mu_adaptive_reserve",
    "hmem_cluster_hawkes_mu_only",
    "hmem_cluster_hawkes_mu_no_excite",
    "hmem_cluster_hawkes_mu_no_inhibit",
}
RERANK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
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
    "that",
    "the",
    "their",
    "them",
    "they",
    "to",
    "was",
    "we",
    "were",
    "with",
    "you",
    "your",
}
QUERY_TEMPORAL_RE = re.compile(
    r"\b("
    r"when|date|day|week|month|year|before|after|latest|earliest|first|last|"
    r"recent|recently|current|currently|previous|previously|next|then|"
    r"january|february|march|april|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
    r")\b",
    re.I,
)
QUERY_MAY_MONTH_RE = re.compile(r"\bMay\b")
QUERY_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{4}s?)\b",
    re.I,
)
QUERY_COMPOSITIONAL_RE = re.compile(
    r"\b("
    r"both|all|list|compare|comparison|relationship|relationships|together|each|"
    r"shared|similar|different|difference|differences|common|mutual|"
    r"how did|why did|what happened after|what happened before|which of|how many"
    r")\b",
    re.I,
)
QUERY_ENTITY_CONJ_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9'_-]+\b.{0,60}\b(?:and|with)\b.{0,60}\b[A-Z][A-Za-z0-9'_-]+\b"
)
QUERY_RELATION_CONJ_RE = re.compile(r"\b(?:between|among)\b", re.I)


def relation_classifier_name(policy: str, *, stream_hmem: bool = False) -> str:
    suffix = policy.removeprefix("hmem_cluster_hawkes")
    return "legacy_cascade_event_pressure_minimal_cluster_embedding_hybrid" + suffix


def effective_relation_candidate_backend(policy: str, args: argparse.Namespace) -> str:
    return "embedding_hybrid"


def effective_embedding_overfetch_k(args: argparse.Namespace) -> int:
    value = int(getattr(args, "embedding_overfetch_k", 0) or 0)
    return value if value > 0 else int(getattr(args, "relation_search_top_k", 80) or 80)

STALE_MARKER_RE = re.compile(
    r"\b(no longer|not anymore|instead|changed|updated|corrected|cancelled|replaced|"
    r"stopped|left|moved|previously|used to|old)\b",
    re.I,
)


def method_name(spec: str, budget: int) -> str:
    spec = spec.strip().removeprefix("mem0_")
    policy = re.sub(r"_b\d+$", "", spec)
    if policy not in POLICY_LABEL:
        supported = ", ".join(POLICY_LABEL)
        raise ValueError(f"Unsupported method '{spec}'. Choose from {supported}")
    return f"mem0_{policy}_b{method_budget(spec, budget)}"


def method_policy(method: str) -> str:
    m = re.fullmatch(r"mem0_([a-z0-9_]+)_b\d+", method)
    if m and m.group(1) in POLICY_LABEL:
        return m.group(1)
    raise ValueError(f"Unsupported method '{method}'")


def method_budget(method: str, default: int) -> int:
    m = re.search(r"_b(\d+)$", method)
    return int(m.group(1)) if m else default


def method_label(method: str) -> str:
    budget = method_budget(method, 0)
    try:
        policy = method_policy(method)
    except ValueError:
        policy = ""
    if policy:
        return f"Mem0 official + {POLICY_LABEL[policy]}-B{budget}"
    return method


def load_source_metadata(source_output: Path) -> dict[str, Any]:
    path = source_output / SOURCE_METHOD / "run_metadata.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        line = f.readline().strip()
    return json.loads(line) if line else {}


def apply_source_defaults(args: argparse.Namespace) -> None:
    meta = load_source_metadata(Path(args.source_output))
    cfg = meta.get("mem0_config", {}) if isinstance(meta.get("mem0_config"), dict) else {}
    mem0_meta = meta.get("mem0", {}) if isinstance(meta.get("mem0"), dict) else {}
    args.source_metadata = meta
    args.mem0_repo = args.mem0_repo or mem0_meta.get("repo_path") or "third_party/mem0"
    args.mem0_llm_provider = args.mem0_llm_provider or cfg.get("llm_provider") or "openai"
    args.mem0_llm_model = args.mem0_llm_model or cfg.get("llm_model") or "qwen3.6-flash"
    args.mem0_llm_base_url = (args.mem0_llm_base_url or cfg.get("llm_base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
    args.mem0_embedder_provider = args.mem0_embedder_provider or cfg.get("embedder_provider") or "huggingface"
    args.mem0_embed_model = args.mem0_embed_model or cfg.get("embed_model") or "multi-qa-MiniLM-L6-cos-v1"
    args.mem0_embed_base_url = (args.mem0_embed_base_url or cfg.get("embed_base_url") or "").rstrip() or None
    args.mem0_embed_cache_dir = args.mem0_embed_cache_dir or cfg.get("embed_cache_dir") or "models/embed"
    args.embedding_dims = int(args.embedding_dims or cfg.get("embedding_dims") or 384)
    args.chat_url = (args.chat_url or meta.get("chat_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
    args.chat_model = args.chat_model or meta.get("answer_model") or "qwen3.6-flash"
    if args.top_k is None:
        args.top_k = int(meta.get("top_k") or 10)
    if args.retrieval_threshold is None:
        args.retrieval_threshold = float(meta.get("retrieval_threshold") or 0.0)


def copy_source_store(args: argparse.Namespace, conv_id: str, target_store: Path) -> Path:
    source_store = Path(args.source_output) / SOURCE_METHOD / "stores" / base.sanitize_id(conv_id)
    if not source_store.exists():
        raise FileNotFoundError(f"Missing source Mem0 store: {source_store}")
    if target_store.exists():
        shutil.rmtree(target_store)
    target_store.parent.mkdir(parents=True, exist_ok=True)

    def ignore_locks(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name == ".lock"}

    shutil.copytree(source_store, target_store, ignore=ignore_locks)
    return source_store


def build_copied_memory(args: argparse.Namespace, store_dir: Path, conv_id: str) -> tuple[Any, dict[str, Any]]:
    api_key = base.load_api_key(args.api_key_env, args.api_key_file)
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = str(store_dir / "mem0_home")
    if args.mem0_embedder_provider == "huggingface" and args.hf_local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    Memory = import_official_memory(Path(args.mem0_repo))
    config = build_mem0_config(
        store_dir=store_dir,
        collection_name=f"{SOURCE_METHOD}_{base.sanitize_id(conv_id)}",
        llm_provider=args.mem0_llm_provider,
        llm_model=args.mem0_llm_model,
        llm_base_url=args.mem0_llm_base_url,
        embedder_provider=args.mem0_embedder_provider,
        embed_model=args.mem0_embed_model,
        embed_base_url=args.mem0_embed_base_url,
        embed_cache_dir=args.mem0_embed_cache_dir,
        embedding_dims=int(args.embedding_dims),
    )
    # Official Mem0's OpenAI-compatible provider validates that an API key is
    # present during client construction even when this stage only performs
    # local get_all/search over an already materialized store. A dummy key keeps
    # no-key local/llama-server evaluation paths usable without sending any
    # Authorization header to the QA server.
    config["llm"]["config"]["api_key"] = api_key or "dummy-no-key-local-search"
    config["llm"]["config"]["max_tokens"] = int(args.mem0_extraction_max_tokens)
    return Memory.from_config(config), config


def conversation_complete(conv_dir: Path, sample: dict[str, Any], limit_questions: int) -> bool:
    expected = len(base.qa_rows(sample, limit_questions=limit_questions))
    rows = base.read_jsonl(conv_dir / "retrieval_final.jsonl")
    return expected > 0 and len({str(r.get("question_id")) for r in rows}) >= expected


def append_conv_csvs(conv_dir: Path, stage: str, row: dict[str, Any], *, latency_ms: float = 0.0) -> None:
    token_fields = ["method", "conversation_id", "question_id", "stage", "input_tokens", "output_tokens", "calls"]
    latency_fields = ["method", "conversation_id", "question_id", "stage", "latency_ms"]
    token_row = dict(row)
    token_row.setdefault("input_tokens", 0)
    token_row.setdefault("output_tokens", 0)
    token_row.setdefault("calls", 0)
    token_row["stage"] = stage
    base.append_csv(conv_dir / "token_usage.csv", token_fields, token_row)
    lat_row = {
        "method": row.get("method", ""),
        "conversation_id": row.get("conversation_id", ""),
        "question_id": row.get("question_id", ""),
        "stage": stage,
        "latency_ms": latency_ms,
    }
    base.append_csv(conv_dir / "latency.csv", latency_fields, lat_row)


def _log_to_conv(conv_dir: Path, name: str, obj: dict[str, Any]) -> None:
    base.append_jsonl(conv_dir / f"{name}.jsonl", obj)


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "stale", "suppressed"}


def _explicit_stale_flag(row: dict[str, Any]) -> bool:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for key in ("stale", "is_stale", "old_memory_stale", "suppressed"):
        if _boolish(row.get(key)) or _boolish(metadata.get(key)):
            return True
    for key in (
        "contradicted_by",
        "hmem_contradicted_by",
        "hmem_epm_contradicted_by",
        "budget_hmem_contradicted_by",
        "budget_hmem_epm_contradicted_by",
        "hmem_sh_contradicted_by",
        "budget_hmem_sh_contradicted_by",
    ):
        if str(row.get(key) or metadata.get(key) or "").strip():
            return True
    return False


def _stale_marker_flag(row: dict[str, Any]) -> bool:
    if _explicit_stale_flag(row):
        return True
    text = str(row.get("memory_text") or row.get("memory") or "")
    return bool(STALE_MARKER_RE.search(text))


def _stale_metrics(top_k: list[dict[str, Any]], k: int = 10) -> dict[str, Any]:
    rows = top_k[:k]
    explicit = [_explicit_stale_flag(r) for r in rows]
    marker = [_stale_marker_flag(r) for r in rows]
    denom = max(1, len(rows))
    return {
        f"stale_hit@{k}": int(any(explicit)),
        f"stale_rate@{k}": sum(1 for x in explicit if x) / denom,
        f"stale_marker@{k}": int(any(marker)),
        f"stale_marker_rate@{k}": sum(1 for x in marker if x) / denom,
    }


def _signed_v4_rerank_enabled(policy: str) -> bool:
    return policy in SIGNED_V4_RERANK_POLICIES


def _search_top_k_for_policy(policy: str, final_k: int) -> int:
    if _signed_v4_rerank_enabled(policy):
        return max(40, 4 * max(1, int(final_k)))
    return max(1, int(final_k))


def _candidate_float(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in row and row.get(key) not in {"", None}:
            try:
                return float(row.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
    return default


def _candidate_nonempty(row: dict[str, Any], *keys: str) -> bool:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for key in keys:
        if str(row.get(key) or metadata.get(key) or "").strip():
            return True
    return False


def _rerank_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[A-Za-z0-9']+", str(text).lower())
        if len(tok) > 1 and tok not in RERANK_STOPWORDS
    }


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _lexical_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(float(len(a) * len(b)))


def _candidate_overlap(row: dict[str, Any], other: dict[str, Any]) -> float:
    a = row.get("_rerank_tokens")
    b = other.get("_rerank_tokens")
    if not isinstance(a, set):
        a = _rerank_tokens(str(row.get("memory_text", "")))
    if not isinstance(b, set):
        b = _rerank_tokens(str(other.get("memory_text", "")))
    return max(_token_jaccard(a, b), _lexical_overlap(a, b))


def _stale_update_risk(row: dict[str, Any]) -> float:
    contradicted = _candidate_nonempty(
        row,
        "budget_hmem_epm_contradicted_by",
        "hmem_epm_contradicted_by",
        "budget_hmem_contradicted_by",
        "hmem_contradicted_by",
        "contradicted_by",
    )
    duplicate = _candidate_nonempty(
        row,
        "budget_hmem_epm_duplicate_of",
        "hmem_epm_duplicate_of",
        "budget_hmem_duplicate_of",
        "hmem_duplicate_of",
        "duplicate_of",
    )
    explicit = _explicit_stale_flag(row)
    marker = _stale_marker_flag(row)
    risk = 0.0
    if contradicted:
        risk = max(risk, 0.90)
    if explicit:
        risk = max(risk, 0.70)
    if duplicate:
        risk = max(risk, 0.45)
    if marker:
        risk = max(risk, 0.30)
    if marker and (duplicate or contradicted or explicit):
        risk = min(1.0, risk + 0.15)
    return risk


def _assign_mem0_norms(candidate_pool: list[dict[str, Any]]) -> None:
    scores = [_candidate_float(row, "mem0_score") for row in candidate_pool]
    lo = min(scores, default=0.0)
    hi = max(scores, default=0.0)
    n = len(candidate_pool)
    for idx, row in enumerate(candidate_pool):
        if hi > lo:
            norm = (_candidate_float(row, "mem0_score") - lo) / (hi - lo)
        elif n > 1:
            norm = 1.0 - (idx / float(n - 1))
        else:
            norm = 1.0
        row["hmem_v4_mem0_norm"] = max(0.0, min(1.0, float(norm)))


def _detect_query_intent(question: str) -> dict[str, Any]:
    text = str(question or "")
    temporal = bool(QUERY_TEMPORAL_RE.search(text) or QUERY_MAY_MONTH_RE.search(text) or QUERY_DATE_RE.search(text))
    compositional = bool(
        QUERY_COMPOSITIONAL_RE.search(text)
        or QUERY_ENTITY_CONJ_RE.search(text)
        or QUERY_RELATION_CONJ_RE.search(text)
    )
    reasons: list[str] = []
    if temporal:
        reasons.append("temporal_cue")
    if compositional:
        reasons.append("compositional_cue")
    if temporal and compositional:
        intent_type = "temporal_compositional"
    elif temporal:
        intent_type = "temporal"
    elif compositional:
        intent_type = "compositional"
    else:
        intent_type = "direct_lookup"
    return {
        "query_intent_schema": QUERY_INTENT_GATE_SCHEMA,
        "query_excitation_gate": bool(temporal or compositional),
        "query_intent_type": intent_type,
        "query_intent_reasons": ",".join(reasons) if reasons else "none",
        "query_temporal_cue": int(temporal),
        "query_compositional_cue": int(compositional),
    }


def _default_query_intent() -> dict[str, Any]:
    return {
        "query_intent_schema": QUERY_INTENT_GATE_SCHEMA,
        "query_excitation_gate": True,
        "query_intent_type": "unspecified",
        "query_intent_reasons": "unspecified",
        "query_temporal_cue": 0,
        "query_compositional_cue": 0,
    }


def _signed_v4_components(
    policy: str,
    row: dict[str, Any],
    selected: list[dict[str, Any]],
    *,
    query_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_intent = query_intent or _default_query_intent()
    query_excitation_gate = bool(query_intent.get("query_excitation_gate", True))
    mem0_norm = _candidate_float(row, "hmem_v4_mem0_norm")
    pos = _candidate_float(row, "budget_hmem_epm_positive_pressure", "hmem_epm_positive_pressure")
    prior = _candidate_float(
        row,
        "budget_hmem_epm_relation_excite_prior",
        "hmem_epm_relation_excite_prior",
        "budget_hmem_epm_p_prior",
        "hmem_epm_p_prior",
    )
    mu = _candidate_float(row, "budget_hmem_epm_mu", "hmem_epm_mu")
    neg = _candidate_float(row, "budget_hmem_epm_negative_pressure", "hmem_epm_negative_pressure")
    redundancy = max((_candidate_overlap(row, prev) for prev in selected), default=0.0)
    risk = _stale_update_risk(row)

    pos_used = pos
    prior_used = prior
    neg_used = neg
    redundancy_used = redundancy
    risk_used = risk
    if policy in {"hmem_embedding_hybrid_mu_only", "hmem_cluster_hawkes_mu_only"}:
        pos_used = prior_used = neg_used = redundancy_used = risk_used = 0.0
    elif policy in {"hmem_embedding_hybrid_mu_no_excite", "hmem_cluster_hawkes_mu_no_excite"}:
        pos_used = prior_used = 0.0
    elif not query_excitation_gate:
        pos_used = prior_used = 0.0

    if policy in {
        "hmem_embedding_hybrid_mu_no_inhibit",
        "hmem_cluster_hawkes_mu",
        "hmem_cluster_hawkes_mu_adaptive_reserve",
        "hmem_cluster_hawkes_mu_no_inhibit",
    }:
        neg_used = redundancy_used = risk_used = 0.0

    score = (
        1.00 * mem0_norm
        + 0.18 * math.tanh(pos_used)
        + 0.08 * math.tanh(prior_used)
        + 0.04 * math.tanh(mu)
        - 0.22 * math.tanh(neg_used)
        - 0.16 * redundancy_used
        - 0.12 * risk_used
    )
    return {
        "schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA,
        "score": score,
        "mem0_norm": mem0_norm,
        "positive_pressure_raw": pos,
        "positive_pressure_used": pos_used,
        "relation_excite_prior_raw": prior,
        "relation_excite_prior_used": prior_used,
        "query_intent_schema": str(query_intent.get("query_intent_schema", QUERY_INTENT_GATE_SCHEMA)),
        "query_excitation_gate": query_excitation_gate,
        "query_intent_type": str(query_intent.get("query_intent_type", "")),
        "query_intent_reasons": str(query_intent.get("query_intent_reasons", "")),
        "query_temporal_cue": int(query_intent.get("query_temporal_cue", 0) or 0),
        "query_compositional_cue": int(query_intent.get("query_compositional_cue", 0) or 0),
        "mu_raw": mu,
        "mu_used": mu,
        "negative_pressure_raw": neg,
        "negative_pressure_used": neg_used,
        "redundancy_raw": redundancy,
        "redundancy_used": redundancy_used,
        "stale_update_risk_raw": risk,
        "stale_update_risk_used": risk_used,
        "contrib_mem0": 1.00 * mem0_norm,
        "contrib_positive_pressure": 0.18 * math.tanh(pos_used),
        "contrib_relation_excite_prior": 0.08 * math.tanh(prior_used),
        "contrib_mu": 0.04 * math.tanh(mu),
        "contrib_negative_pressure": -0.22 * math.tanh(neg_used),
        "contrib_redundancy": -0.16 * redundancy_used,
        "contrib_stale_update_risk": -0.12 * risk_used,
    }


def _attach_signed_v4_component(row: dict[str, Any], component: dict[str, Any]) -> None:
    row["hmem_v4_rerank_score"] = component["score"]
    row["hmem_v4_rerank_components"] = component
    row["hmem_v4_redundancy_to_selected"] = component["redundancy_raw"]
    row["hmem_v4_stale_update_risk"] = component["stale_update_risk_raw"]


def _signed_v4_topk_diagnostics(
    final_top_k: list[dict[str, Any]],
    candidate_pool: list[dict[str, Any]],
    *,
    k: int,
    enabled: bool,
    search_top_k: int,
    query_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_intent = query_intent or _default_query_intent()
    rows = final_top_k[:k]
    comps = [
        r.get("hmem_v4_rerank_components")
        for r in rows
        if isinstance(r.get("hmem_v4_rerank_components"), dict)
    ]
    redundancies = [float(c.get("redundancy_raw", 0.0) or 0.0) for c in comps]
    risks = [float(c.get("stale_update_risk_raw", 0.0) or 0.0) for c in comps]

    def comp_mean(key: str) -> float:
        return mean([float(c.get(key, 0.0) or 0.0) for c in comps])

    return {
        "hmem_v4_rerank_enabled": bool(enabled),
        "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if enabled else "",
        "query_intent_schema": str(query_intent.get("query_intent_schema", QUERY_INTENT_GATE_SCHEMA)) if enabled else "",
        "query_excitation_gate": bool(query_intent.get("query_excitation_gate", True)) if enabled else "",
        "query_intent_type": str(query_intent.get("query_intent_type", "")) if enabled else "",
        "query_intent_reasons": str(query_intent.get("query_intent_reasons", "")) if enabled else "",
        "query_temporal_cue": int(query_intent.get("query_temporal_cue", 0) or 0) if enabled else "",
        "query_compositional_cue": int(query_intent.get("query_compositional_cue", 0) or 0) if enabled else "",
        "overfetch_top_k_requested": int(search_top_k),
        "overfetch_pool_size": len(candidate_pool),
        f"top_k_redundancy_mean@{k}": mean(redundancies),
        f"top_k_redundancy_max@{k}": max(redundancies or [0.0]),
        f"top_k_stale_update_risk_mean@{k}": mean(risks),
        f"top_k_stale_update_risk_max@{k}": max(risks or [0.0]),
        f"top_k_stale_update_risk_hit@{k}": int(any(r > 0.0 for r in risks)),
        "rerank_score_mean": comp_mean("score"),
        "rerank_mem0_norm_mean": comp_mean("mem0_norm"),
        "rerank_positive_pressure_mean": comp_mean("positive_pressure_raw"),
        "rerank_positive_pressure_used_mean": comp_mean("positive_pressure_used"),
        "rerank_relation_excite_prior_mean": comp_mean("relation_excite_prior_raw"),
        "rerank_relation_excite_prior_used_mean": comp_mean("relation_excite_prior_used"),
        "rerank_mu_mean": comp_mean("mu_raw"),
        "rerank_negative_pressure_mean": comp_mean("negative_pressure_raw"),
        "rerank_negative_pressure_used_mean": comp_mean("negative_pressure_used"),
        "rerank_redundancy_used_mean": comp_mean("redundancy_used"),
        "rerank_stale_update_risk_used_mean": comp_mean("stale_update_risk_used"),
    }


def _signed_v4_rerank_candidates(
    policy: str,
    candidate_pool: list[dict[str, Any]],
    *,
    final_k: int,
    query_intent: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    query_intent = query_intent or _default_query_intent()
    _assign_mem0_norms(candidate_pool)
    for row in candidate_pool:
        row["_rerank_tokens"] = _rerank_tokens(str(row.get("memory_text", "")))
        _attach_signed_v4_component(row, _signed_v4_components(policy, row, [], query_intent=query_intent))
        row["hmem_v4_initial_rerank_components"] = row["hmem_v4_rerank_components"]

    selected: list[dict[str, Any]] = []
    remaining = list(candidate_pool)
    target = max(0, int(final_k))
    while remaining and len(selected) < target:
        scored: list[tuple[float, int, str, dict[str, Any], dict[str, Any]]] = []
        for row in remaining:
            component = _signed_v4_components(policy, row, selected, query_intent=query_intent)
            scored.append(
                (
                    float(component["score"]),
                    int(row.get("mem0_rank", 0) or 0),
                    str(row.get("memory_id", "")),
                    row,
                    component,
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        _, _, _, chosen, component = scored[0]
        _attach_signed_v4_component(chosen, component)
        chosen["final_rank"] = len(selected) + 1
        selected.append(chosen)
        remaining = [row for row in remaining if row is not chosen]

    selected_ids = {str(row.get("memory_id", "")) for row in selected}
    for row in candidate_pool:
        row["hmem_v4_selected_for_final_top_k"] = str(row.get("memory_id", "")) in selected_ids
        row["hmem_v4_redundancy_to_final_top_k"] = max(
            (
                _candidate_overlap(row, chosen)
                for chosen in selected
                if str(chosen.get("memory_id", "")) != str(row.get("memory_id", ""))
            ),
            default=0.0,
        )
        row.pop("_rerank_tokens", None)
    return selected, candidate_pool


def _retrieval_budget_fields(decision: dict[str, Any]) -> dict[str, Any]:
    if not decision:
        return {}
    keep_keys = [
        "rank",
        "budget_score",
        "keep",
        "reason",
        "budget_policy",
        "proxy_baseline",
        "equivalence_group",
        "leakage_policy",
        "baseline_features",
        "cluster_id",
        "cluster_size",
        "cluster_quota",
        "cluster_rank",
        "cluster_score",
        "cluster_allocation_score",
        "cluster_centrality_score",
        "cluster_representative",
        "cluster_salience",
        "cluster_priority",
        "cluster_over_budget",
        "soft_selection_enabled",
        "selection_bucket",
        "soft_selection_score",
        "soft_hawkes_score",
        "soft_redundancy_penalty",
        "soft_cluster_repeat_penalty",
        "soft_cluster_coverage_bonus",
        "soft_selected_count_in_cluster",
        "adaptive_reserve_score",
        "rare_fact_score",
        "rare_fact_specificity",
        "rare_fact_entity_rarity",
        "rare_fact_entity_count",
        "rare_fact_numeric_count",
        "rare_fact_source_turn_count",
        "rare_fact_singleton",
        "support_score",
        "support_neighbor_count",
        "recency_score",
        "info_score",
        "duplicate_suppressed",
        "duplicate_suppressed_by",
        "update_suppressed",
        "update_suppressed_by",
        "memory_strength_proxy",
        "recall_count_proxy",
        "memorybank_retention_score",
        "memorybank_elapsed_norm",
        "memorybank_last_recall_order",
        "memorybank_trace_source",
        "lfu_access_count",
        "lfu_hit_count",
        "lfu_update_count",
        "lfu_insert_count",
        "lfu_frequency",
        "lfu_observed_frequency",
        "lfu_last_activity_proxy",
        "lfu_preqa_trace_access_count",
        "lfu_preqa_trace_hit_count",
        "lfu_preqa_trace_update_count",
        "lfu_aging_decay_rate",
        "lfu_age_norm",
        "lfu_age_multiplier",
        "importance_proxy",
        "adaptive_decay_rate",
        "utility_proxy",
        "visit_proxy",
        "interaction_length_proxy",
        "recency_heat",
        "powermem_access_count",
        "powermem_memory_type",
        "powermem_decay_rate",
        "powermem_retention",
        "powermem_last_access_order",
        "powermem_trace_source",
        "fademem_strength",
        "fademem_importance",
        "fademem_layer",
        "fademem_lambda",
        "fademem_shape_beta",
        "fademem_access_rate",
        "fademem_reinforcement_count",
        "fademem_trace_source",
        "memoryos_segment_id",
        "memoryos_heat",
        "memoryos_n_visit",
        "memoryos_l_interaction",
        "memoryos_recency",
        "memoryos_last_visit_order",
        "memoryos_trace_source",
        "gbdt_probability",
        "hmem_lambda",
        "hmem_positive_state",
        "hmem_negative_state",
        "hmem_score",
        "hmem_duplicate_of",
        "hmem_contradicted_by",
        "hmem_epm_score",
        "hmem_epm_mu",
        "hmem_epm_mu_freq_norm",
        "hmem_epm_mu_semantic_support_norm",
        "hmem_epm_mu_info_norm",
        "hmem_epm_mu_recency_norm",
        "hmem_epm_mu_raw",
        "hmem_epm_mu_observed_frequency",
        "hmem_epm_mu_semantic_support_sum",
        "hmem_epm_relation_excite_prior",
        "hmem_epm_score_no_mu",
        "hmem_epm_score_with_mu",
        "hmem_epm_positive_pressure",
        "hmem_epm_negative_pressure",
        "hmem_epm_p_prior",
        "hmem_epm_n_prior",
        "hmem_epm_p_short",
        "hmem_epm_p_long",
        "hmem_epm_n_short",
        "hmem_epm_n_long",
        "hmem_epm_positive_events",
        "hmem_epm_negative_events",
        "hmem_epm_omega_short",
        "hmem_epm_omega_long",
        "hmem_epm_duplicate_of",
        "hmem_epm_contradicted_by",
        "hmem_ranking_score",
        "relation_candidate_scope",
        "hmem_sh_lambda",
        "hmem_sh_mu",
        "hmem_sh_positive_pressure",
        "hmem_sh_negative_pressure",
        "hmem_sh_alpha_pos_last",
        "hmem_sh_alpha_neg_last",
        "hmem_sh_omega_pos",
        "hmem_sh_omega_neg",
        "hmem_sh_duplicate_of",
        "hmem_sh_contradicted_by",
        "hmem_sho_lambda",
        "hmem_sho_mu",
        "hmem_sho_positive_pressure",
        "hmem_sho_negative_pressure",
        "hmem_sho_alpha_pos_last",
        "hmem_sho_alpha_neg_last",
        "hmem_sho_omega_pos",
        "hmem_sho_omega_neg",
        "hmem_sho_update_count",
        "hmem_sho_duplicate_of",
        "hmem_sho_contradicted_by",
        "relation_candidate_backend",
        "learned_policy_variant",
        "learning_signal",
    ]
    return {f"budget_{key}": decision.get(key) for key in keep_keys if key in decision}


def prune_and_retrieve_one(
    method: str,
    sample: dict[str, Any],
    args: argparse.Namespace,
    *,
    relation_judge_client: Any | None,
) -> dict[str, Any]:
    conv_id = str(sample.get("sample_id", "unknown"))
    safe_conv = base.sanitize_id(conv_id)
    method_root = Path(args.output) / method
    conv_dir = method_root / "conversations" / safe_conv
    target_store = method_root / "stores" / safe_conv
    if conversation_complete(conv_dir, sample, int(args.limit_questions)) and not args.overwrite:
        return {"method": method, "conversation_id": conv_id, "status": "skipped_complete"}

    shutil.rmtree(conv_dir, ignore_errors=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    memory = None
    config: dict[str, Any] = {}
    try:
        source_store = copy_source_store(args, conv_id, target_store)
        memory, config = build_copied_memory(args, target_store, conv_id)
        user_id = f"locomo_mem0_official_{safe_conv}"
        filters = {"user_id": user_id}
        source_conv_dir = Path(args.source_output) / SOURCE_METHOD / "conversations" / safe_conv
        extracted_path = source_conv_dir / "extracted_memories.jsonl"
        records, source_rows = load_records_from_memory(
            memory,
            filters=filters,
            extracted_path=extracted_path,
            top_k=int(args.get_all_top_k),
            conversation_id=conv_id,
        )
        if not records:
            raise RuntimeError(f"No Mem0 memories found in copied store for {conv_id}")

        policy = method_policy(method)
        budget = int(args.memory_budget)
        relation_candidate_backend = effective_relation_candidate_backend(policy, args)
        context = {
            "memory": memory,
            "method": method,
            "filters": filters,
            "relation_top_m": args.relation_top_m,
            "relation_search_top_k": args.relation_search_top_k,
            "relation_candidate_backend": relation_candidate_backend,
            "cluster_distance_threshold": args.cluster_distance_threshold,
            "cluster_refinement_repair": bool(getattr(args, "cluster_refinement_repair", False)),
            "cluster_adaptive_target_ratio": args.cluster_adaptive_target_ratio,
            "cluster_adaptive_threshold_min": args.cluster_adaptive_threshold_min,
            "cluster_adaptive_threshold_max": args.cluster_adaptive_threshold_max,
            "cluster_adaptive_threshold_steps": args.cluster_adaptive_threshold_steps,
            "cluster_rare_fact_reserve_ratio": args.cluster_rare_fact_reserve_ratio,
            "cluster_soft_rare_weight": args.cluster_soft_rare_weight,
            "cluster_soft_coverage_bonus": args.cluster_soft_coverage_bonus,
            "cluster_soft_repeat_penalty": args.cluster_soft_repeat_penalty,
            "cluster_soft_redundancy_penalty": args.cluster_soft_redundancy_penalty,
            "embedding_overfetch_k": effective_embedding_overfetch_k(args),
            "embedding_score_scale": args.embedding_score_scale,
            "embedding_score_offset": args.embedding_score_offset,
            "embedding_rerank_semantic_weight": args.embedding_rerank_semantic_weight,
            "embedding_rerank_lexical_weight": args.embedding_rerank_lexical_weight,
            "embedding_rerank_entity_weight": args.embedding_rerank_entity_weight,
            "hmem_mu_floor": args.hmem_mu_floor,
            "hmem_mu_scale": args.hmem_mu_scale,
            "hmem_mu_cap": args.hmem_mu_cap,
            "hmem_mu_freq_weight": args.hmem_mu_freq_weight,
            "hmem_mu_semantic_weight": args.hmem_mu_semantic_weight,
            "hmem_mu_info_weight": args.hmem_mu_info_weight,
            "hmem_mu_recency_weight": args.hmem_mu_recency_weight,
            "direct_nli_model": args.direct_nli_model,
            "direct_nli_cache_dir": args.direct_nli_cache_dir or str(Path(args.output) / "direct_nli_cache"),
            "direct_nli_batch_size": args.direct_nli_batch_size,
            "direct_nli_device": args.direct_nli_device,
            "direct_nli_max_length": args.direct_nli_max_length,
            "direct_nli_local_files_only": args.direct_nli_local_files_only,
            "use_llm_relation_judge": args.use_llm_relation_judge,
            "llm_relation_client": relation_judge_client,
            "relation_judge_max_tokens": args.relation_judge_max_tokens,
            "conversation_id": conv_id,
            "source_output": args.source_output,
            "output": args.output,
            "source_store": str(source_store),
            "target_store": str(target_store),
            "history_db": str(source_store / "history.db"),
            "data_path": args.data,
            "semantic_neighbor_top_k": args.semantic_neighbor_top_k,
            "baseline_trace_top_k": args.baseline_trace_top_k,
            "baseline_trace_threshold": args.baseline_trace_threshold,
            "api_key_env": args.api_key_env,
            "api_key_file": args.api_key_file,
            "mem0_repo": args.mem0_repo,
            "mem0_llm_provider": args.mem0_llm_provider,
            "mem0_llm_model": args.mem0_llm_model,
            "mem0_llm_base_url": args.mem0_llm_base_url,
            "mem0_extraction_max_tokens": args.mem0_extraction_max_tokens,
            "mem0_embedder_provider": args.mem0_embedder_provider,
            "mem0_embed_model": args.mem0_embed_model,
            "mem0_embed_base_url": args.mem0_embed_base_url,
            "mem0_embed_cache_dir": args.mem0_embed_cache_dir,
            "embedding_dims": args.embedding_dims,
            "hf_local_files_only": args.hf_local_files_only,
            "log": lambda name, obj: _log_to_conv(conv_dir, name, obj),
        }
        rank_t0 = base.now_ms()
        decisions = rank_records(method, records, budget, context)
        rank_latency_ms = base.now_ms() - rank_t0
        append_conv_csvs(
            conv_dir,
            "rank",
            {"method": method, "conversation_id": conv_id},
            latency_ms=rank_latency_ms,
        )
        for decision in decisions:
            decision["method"] = method
            decision["conversation_id"] = conv_id
        decision_by_id = {str(d.get("memory_id")): d for d in decisions}
        first_decision = decisions[0] if decisions else {}
        baseline_meta = {
            "proxy_baseline": bool(
                first_decision.get("proxy_baseline", policy not in NON_PROXY_POLICIES)
            ),
            "equivalence_group": str(first_decision.get("equivalence_group", "")),
            "leakage_policy": str(first_decision.get("leakage_policy", "")),
        }

        deleted = 0
        delete_errors = 0
        for decision in decisions:
            t0 = base.now_ms()
            if decision["keep"]:
                decision["delete_latency_ms"] = 0.0
                decision["delete_status"] = "not_requested"
            else:
                try:
                    memory.delete(memory_id=decision["memory_id"])
                    decision["delete_status"] = "ok"
                    deleted += 1
                except Exception as exc:
                    delete_errors += 1
                    decision["delete_status"] = "error"
                    decision["delete_error"] = repr(exc)
                    base.append_jsonl(
                        conv_dir / "errors.jsonl",
                        {
                            "method": method,
                            "conversation_id": conv_id,
                            "stage": "delete",
                            "memory_id": decision["memory_id"],
                            "error": repr(exc),
                        },
                    )
                decision["delete_latency_ms"] = base.now_ms() - t0
                append_conv_csvs(conv_dir, "delete", {"method": method, "conversation_id": conv_id}, latency_ms=decision["delete_latency_ms"])
            base.append_jsonl(conv_dir / "external_prune_actions.jsonl", decision)
            if not decision["keep"]:
                base.append_jsonl(
                    conv_dir / "hmem_events.jsonl",
                    {
                        "method": method,
                        "conversation_id": conv_id,
                        "event": "budget_delete",
                        "target": decision["memory_id"],
                        "policy": policy,
                        "budget_score": decision["budget_score"],
                        "rank": decision["rank"],
                    },
                )

        pruned_rows = list((memory.get_all(filters=filters, top_k=int(args.get_all_top_k)) or {}).get("results", []))
        pruned_count = len(pruned_rows)
        if budget > 0 and pruned_count > budget:
            base.append_jsonl(
                conv_dir / "errors.jsonl",
                {
                    "method": method,
                    "conversation_id": conv_id,
                    "stage": "budget_check",
                    "error": f"pruned store has {pruned_count} memories, budget is {budget}",
                },
            )

        base.append_jsonl(
            conv_dir / "graph_snapshots.jsonl",
            {
                "method": method,
                "conversation_id": conv_id,
                "source_store": str(source_store),
                "copied_store": str(target_store),
                "source_unbounded_memories": len(source_rows),
                "num_memories": pruned_count,
                "memory_bank_tokens": sum(base.approx_tokens(str(m.get("memory", ""))) for m in pruned_rows),
                "budget": budget,
                "budget_policy": policy,
                "rank_latency_ms": rank_latency_ms,
                "rank_ms_per_source_memory": rank_latency_ms / max(1, len(source_rows)),
                "rank_ms_per_retained_memory": rank_latency_ms / max(1, pruned_count),
                "deleted_memories": deleted,
                "delete_errors": delete_errors,
                "paper_ready_relation": True,
                "relation_classifier": relation_classifier_name(policy),
                "relation_candidate_backend": relation_candidate_backend,
                "cluster_distance_threshold": args.cluster_distance_threshold if policy.startswith("hmem_cluster") else "",
                "cluster_adaptive_target_ratio": args.cluster_adaptive_target_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "cluster_rare_fact_reserve_ratio": args.cluster_rare_fact_reserve_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "cluster_soft_rare_weight": args.cluster_soft_rare_weight if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "cluster_soft_coverage_bonus": args.cluster_soft_coverage_bonus if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "cluster_soft_repeat_penalty": args.cluster_soft_repeat_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "cluster_soft_redundancy_penalty": args.cluster_soft_redundancy_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                "use_llm_relation_judge": args.use_llm_relation_judge if policy in RELATION_JUDGE_POLICIES else False,
                "base_intensity_enabled": policy in MU_POLICIES,
                "mu_feature_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if policy in MU_POLICIES else "",
                "hmem_v4_rerank_enabled": _signed_v4_rerank_enabled(policy),
                "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                "hmem_v4_query_intent_gate_schema": QUERY_INTENT_GATE_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                "hmem_v4_overfetch_top_k": _search_top_k_for_policy(policy, int(args.top_k)),
                "hmem_mu_floor": args.hmem_mu_floor if policy in MU_POLICIES else "",
                "hmem_mu_scale": args.hmem_mu_scale if policy in MU_POLICIES else "",
                "hmem_mu_cap": args.hmem_mu_cap if policy in MU_POLICIES else "",
                "hmem_mu_freq_weight": args.hmem_mu_freq_weight if policy in MU_POLICIES else "",
                "hmem_mu_semantic_weight": args.hmem_mu_semantic_weight if policy in MU_POLICIES else "",
                "hmem_mu_info_weight": args.hmem_mu_info_weight if policy in MU_POLICIES else "",
                "hmem_mu_recency_weight": args.hmem_mu_recency_weight if policy in MU_POLICIES else "",
                "direct_nli_model": args.direct_nli_model if policy in DIRECT_NLI_POLICIES else "",
                "direct_nli_cache_dir": (args.direct_nli_cache_dir or str(Path(args.output) / "direct_nli_cache")) if policy in DIRECT_NLI_POLICIES else "",
                "direct_nli_batch_size": args.direct_nli_batch_size if policy in DIRECT_NLI_POLICIES else "",
                "direct_nli_device": args.direct_nli_device if policy in DIRECT_NLI_POLICIES else "",
                "direct_nli_max_length": args.direct_nli_max_length if policy in DIRECT_NLI_POLICIES else "",
                "direct_nli_local_files_only": args.direct_nli_local_files_only if policy in DIRECT_NLI_POLICIES else "",
                **baseline_meta,
            },
        )

        existing_qids: set[str] = set()
        final_k = int(args.top_k)
        signed_rerank = _signed_v4_rerank_enabled(policy)
        search_top_k = _search_top_k_for_policy(policy, final_k)
        for q in base.qa_rows(sample, limit_questions=int(args.limit_questions)):
            if q["question_id"] in existing_qids:
                continue
            t0 = base.now_ms()
            try:
                result = memory.search(
                    q["question"],
                    top_k=search_top_k,
                    filters=filters,
                    threshold=float(args.retrieval_threshold),
                    rerank=False,
                )
                raw_rows = list((result or {}).get("results", []))
                latency = base.now_ms() - t0
            except Exception as exc:
                raw_rows = []
                latency = base.now_ms() - t0
                base.append_jsonl(
                    conv_dir / "errors.jsonl",
                    {
                        "method": method,
                        "conversation_id": conv_id,
                        "question_id": q["question_id"],
                        "stage": "search",
                        "error": repr(exc),
                    },
                )

            candidate_pool = []
            for rank, item in enumerate(raw_rows, start=1):
                decision = decision_by_id.get(str(item.get("id", "")), {})
                candidate_pool.append(
                    {
                        "memory_id": str(item.get("id", "")),
                        "memory_text": str(item.get("memory", "")),
                        "mem0_rank": rank,
                        "final_rank": rank,
                        "mem0_score": float(item.get("score", 0.0) or 0.0),
                        "metadata": item.get("metadata") or {},
                        **_retrieval_budget_fields(decision),
                    }
                )
            rerank_t0 = base.now_ms()
            query_intent = _detect_query_intent(q["question"]) if signed_rerank else _default_query_intent()
            if signed_rerank:
                final_top_k, candidate_pool = _signed_v4_rerank_candidates(
                    policy,
                    candidate_pool,
                    final_k=final_k,
                    query_intent=query_intent,
                )
            else:
                final_top_k = candidate_pool[:final_k]
                for rank, item in enumerate(final_top_k, start=1):
                    item["final_rank"] = rank
            rerank_latency_ms = base.now_ms() - rerank_t0 if signed_rerank else 0.0
            diagnostics = _signed_v4_topk_diagnostics(
                final_top_k,
                candidate_pool,
                k=final_k,
                enabled=signed_rerank,
                search_top_k=search_top_k,
                query_intent=query_intent,
            )
            base.append_jsonl(
                conv_dir / "retrieval_candidates.jsonl",
                {
                    "method": method,
                    "conversation_id": conv_id,
                    "question_id": q["question_id"],
                    "question": q["question"],
                    "candidate_top_k": final_top_k,
                    "candidate_pool": candidate_pool,
                    "hmem_v4_rerank_enabled": signed_rerank,
                    "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if signed_rerank else "",
                    "query_intent_schema": query_intent["query_intent_schema"] if signed_rerank else "",
                    "query_excitation_gate": query_intent["query_excitation_gate"] if signed_rerank else "",
                    "query_intent_type": query_intent["query_intent_type"] if signed_rerank else "",
                    "query_intent_reasons": query_intent["query_intent_reasons"] if signed_rerank else "",
                    "overfetch_top_k_requested": search_top_k,
                    "overfetch_pool_size": len(candidate_pool),
                    "retrieval_latency_ms": latency,
                    "rerank_latency_ms": rerank_latency_ms,
                    **diagnostics,
                },
            )
            metrics = base.compute_retrieval_metrics(final_top_k, pruned_rows, q)
            stale = _stale_metrics(final_top_k, k=10)
            row = {
                "method": method,
                "conversation_id": conv_id,
                "question_id": q["question_id"],
                "question": q["question"],
                "gold_answer": q["gold_answer"],
                "category": q["category"],
                "raw_category": q["raw_category"],
                "evidence": q["evidence"],
                "adversarial_answer": q.get("adversarial_answer", ""),
                "final_top_k": final_top_k,
                "retrieval_latency_ms": latency,
                "rerank_latency_ms": rerank_latency_ms,
                "memory_budget": budget,
                "budget_policy": policy,
                **diagnostics,
                **metrics,
                **stale,
                "evidence_survival@B": metrics.get("evidence_survival", 0),
            }
            base.append_jsonl(conv_dir / "retrieval_final.jsonl", row)
            existing_qids.add(q["question_id"])
            append_conv_csvs(
                conv_dir,
                "search",
                {
                    "method": method,
                    "conversation_id": conv_id,
                    "question_id": q["question_id"],
                    "input_tokens": base.approx_tokens(q["question"]),
                },
                latency_ms=latency,
            )
            if rerank_latency_ms > 0.0:
                append_conv_csvs(
                    conv_dir,
                    "rerank",
                    {
                        "method": method,
                        "conversation_id": conv_id,
                        "question_id": q["question_id"],
                    },
                    latency_ms=rerank_latency_ms,
                )

        (conv_dir / "run_metadata.json").write_text(
            base.jdump(
                {
                    "method": method,
                    "method_label": method_label(method),
                    "conversation_id": conv_id,
                    "source_output": str(args.source_output),
                    "source_method": SOURCE_METHOD,
                    "source_unbounded_store_read_only": True,
                    "copied_store": str(target_store),
                    "collection_name": f"{SOURCE_METHOD}_{safe_conv}",
                    "user_id": user_id,
                    "memory_budget": budget,
                    "budget_policy": policy,
                    "relation_classifier": relation_classifier_name(policy, stream_hmem=True),
                    "relation_candidate_backend": relation_candidate_backend,
                    "cluster_distance_threshold": args.cluster_distance_threshold if policy.startswith("hmem_cluster") else "",
                    "cluster_adaptive_target_ratio": args.cluster_adaptive_target_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_rare_fact_reserve_ratio": args.cluster_rare_fact_reserve_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_rare_weight": args.cluster_soft_rare_weight if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_coverage_bonus": args.cluster_soft_coverage_bonus if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_repeat_penalty": args.cluster_soft_repeat_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_redundancy_penalty": args.cluster_soft_redundancy_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "embedding_overfetch_k": effective_embedding_overfetch_k(args),
                    "embedding_score_scale": args.embedding_score_scale,
                    "embedding_score_offset": args.embedding_score_offset,
                    "embedding_rerank_semantic_weight": args.embedding_rerank_semantic_weight,
                    "embedding_rerank_lexical_weight": args.embedding_rerank_lexical_weight,
                    "embedding_rerank_entity_weight": args.embedding_rerank_entity_weight,
                    "base_intensity_enabled": policy in MU_POLICIES,
                    "mu_feature_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if policy in MU_POLICIES else "",
                    "hmem_v4_rerank_enabled": _signed_v4_rerank_enabled(policy),
                    "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                    "hmem_v4_query_intent_gate_schema": QUERY_INTENT_GATE_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                    "hmem_v4_overfetch_top_k": _search_top_k_for_policy(policy, int(args.top_k)),
                    "hmem_mu_floor": args.hmem_mu_floor if policy in MU_POLICIES else "",
                    "hmem_mu_scale": args.hmem_mu_scale if policy in MU_POLICIES else "",
                    "hmem_mu_cap": args.hmem_mu_cap if policy in MU_POLICIES else "",
                    "hmem_mu_freq_weight": args.hmem_mu_freq_weight if policy in MU_POLICIES else "",
                    "hmem_mu_semantic_weight": args.hmem_mu_semantic_weight if policy in MU_POLICIES else "",
                    "hmem_mu_info_weight": args.hmem_mu_info_weight if policy in MU_POLICIES else "",
                    "hmem_mu_recency_weight": args.hmem_mu_recency_weight if policy in MU_POLICIES else "",
                    "direct_nli_model": args.direct_nli_model if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_cache_dir": (args.direct_nli_cache_dir or str(Path(args.output) / "direct_nli_cache")) if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_batch_size": args.direct_nli_batch_size if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_device": args.direct_nli_device if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_max_length": args.direct_nli_max_length if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_local_files_only": args.direct_nli_local_files_only if policy in DIRECT_NLI_POLICIES else "",
                    "use_llm_relation_judge": args.use_llm_relation_judge if policy in RELATION_JUDGE_POLICIES else False,
                    **baseline_meta,
                    "mem0_runtime_config": redacted_mem0_config(config),
                    "source_memory_count": len(source_rows),
                    "pruned_memory_count": pruned_count,
                    "deleted_memory_count": deleted,
                    "questions": len(base.qa_rows(sample, limit_questions=int(args.limit_questions))),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "method": method,
            "conversation_id": conv_id,
            "status": "ok",
            "source_memories": len(source_rows),
            "pruned_memories": pruned_count,
            "deleted_memories": deleted,
            "delete_errors": delete_errors,
        }
    except Exception as exc:
        base.append_jsonl(
            conv_dir / "errors.jsonl",
            {
                "method": method,
                "conversation_id": conv_id,
                "stage": "conversation",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        return {"method": method, "conversation_id": conv_id, "status": "error", "error": repr(exc)}
    finally:
        if memory is not None:
            base.close_memory(memory)


def merge_method_outputs(root: Path, methods: list[str]) -> None:
    jsonl_names = [
        "external_prune_actions.jsonl",
        "relation_pair_logs.jsonl",
        "nli_logs.jsonl",
        "relation_judge_logs.jsonl",
        "hmem_events.jsonl",
        "hmem_learned_manifest.jsonl",
        "hmem_event_pressure_minimal_manifest.jsonl",
        "hmem_cluster_manifest.jsonl",
        "hmem_refinement_pairs.jsonl",
        "hmem_refinement_swaps.jsonl",
        "hmem_signed_hawkes_training.jsonl",
        "hmem_signed_hawkes_online_manifest.jsonl",
        "lfu_trace_logs.jsonl",
        "memorybank_trace_logs.jsonl",
        "powermem_trace_logs.jsonl",
        "fademem_trace_logs.jsonl",
        "memoryos_trace_logs.jsonl",
        "baseline_feature_logs.jsonl",
        "gbdt_model_manifest.jsonl",
        "graph_snapshots.jsonl",
        "retrieval_candidates.jsonl",
        "retrieval_final.jsonl",
        "errors.jsonl",
    ]
    csv_names = {
        "token_usage.csv": ["method", "conversation_id", "question_id", "stage", "input_tokens", "output_tokens", "calls"],
        "latency.csv": ["method", "conversation_id", "question_id", "stage", "latency_ms"],
    }
    for method in methods:
        method_root = root / method
        conv_dirs = sorted((method_root / "conversations").glob("*"))
        for name in jsonl_names:
            rows: list[dict[str, Any]] = []
            for conv_dir in conv_dirs:
                rows.extend(base.read_jsonl(conv_dir / name))
            base.write_jsonl(method_root / name, rows)
        for name, fields in csv_names.items():
            out = method_root / name
            out.unlink(missing_ok=True)
            base.ensure_csv(out, fields)
            for conv_dir in conv_dirs:
                for row in base.read_csv_rows(conv_dir / name):
                    base.append_csv(out, fields, row)


def run_prune_retrieve(args: argparse.Namespace, methods: list[str], relation_judge_client: Any | None) -> None:
    data = base.load_data(Path(args.data))
    if args.conversation_ids:
        wanted = {x.strip() for x in args.conversation_ids.split(",") if x.strip()}
        data = [sample for sample in data if str(sample.get("sample_id", "")) in wanted]
    if args.limit_conversations:
        data = data[: int(args.limit_conversations)]
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    for method in methods:
        policy = method_policy(method)
        baseline_meta = policy_metadata(policy)
        relation_candidate_backend = effective_relation_candidate_backend(policy, args)
        method_root = root / method
        method_root.mkdir(parents=True, exist_ok=True)
        (method_root / "run_metadata.json").write_text(
            base.jdump(
                {
                    "stage": "mem0_official_external_budget",
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "method": method,
                    "method_label": method_label(method),
                    "source_output": args.source_output,
                    "source_method": SOURCE_METHOD,
                    "memory_budget": args.memory_budget,
                    "cluster_refinement_repair": bool(getattr(args, "cluster_refinement_repair", False)),
                    "refinement_direct_nli_model": args.direct_nli_model if getattr(args, "cluster_refinement_repair", False) else "",
                    "refinement_direct_nli_device": args.direct_nli_device if getattr(args, "cluster_refinement_repair", False) else "",
                    "budget_policy": policy,
                    **baseline_meta,
                    "relation_top_m": args.relation_top_m,
                    "relation_search_top_k": args.relation_search_top_k,
                    "semantic_neighbor_top_k": args.semantic_neighbor_top_k,
                    "baseline_trace_top_k": args.baseline_trace_top_k,
                    "baseline_trace_threshold": args.baseline_trace_threshold,
                    "relation_classifier": relation_classifier_name(policy, stream_hmem=True),
                    "relation_candidate_backend": relation_candidate_backend,
                    "cluster_distance_threshold": args.cluster_distance_threshold if policy.startswith("hmem_cluster") else "",
                    "cluster_adaptive_target_ratio": args.cluster_adaptive_target_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_rare_fact_reserve_ratio": args.cluster_rare_fact_reserve_ratio if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_rare_weight": args.cluster_soft_rare_weight if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_coverage_bonus": args.cluster_soft_coverage_bonus if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_repeat_penalty": args.cluster_soft_repeat_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "cluster_soft_redundancy_penalty": args.cluster_soft_redundancy_penalty if policy == "hmem_cluster_hawkes_mu_adaptive_reserve" else "",
                    "embedding_overfetch_k": effective_embedding_overfetch_k(args),
                    "embedding_score_scale": args.embedding_score_scale,
                    "embedding_score_offset": args.embedding_score_offset,
                    "embedding_rerank_semantic_weight": args.embedding_rerank_semantic_weight,
                    "embedding_rerank_lexical_weight": args.embedding_rerank_lexical_weight,
                    "embedding_rerank_entity_weight": args.embedding_rerank_entity_weight,
                    "base_intensity_enabled": policy in MU_POLICIES,
                    "mu_feature_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if policy in MU_POLICIES else "",
                    "hmem_v4_rerank_enabled": _signed_v4_rerank_enabled(policy),
                    "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                    "hmem_v4_query_intent_gate_schema": QUERY_INTENT_GATE_SCHEMA if _signed_v4_rerank_enabled(policy) else "",
                    "hmem_v4_overfetch_top_k": _search_top_k_for_policy(policy, int(args.top_k)),
                    "hmem_mu_floor": args.hmem_mu_floor if policy in MU_POLICIES else "",
                    "hmem_mu_scale": args.hmem_mu_scale if policy in MU_POLICIES else "",
                    "hmem_mu_cap": args.hmem_mu_cap if policy in MU_POLICIES else "",
                    "hmem_mu_freq_weight": args.hmem_mu_freq_weight if policy in MU_POLICIES else "",
                    "hmem_mu_semantic_weight": args.hmem_mu_semantic_weight if policy in MU_POLICIES else "",
                    "hmem_mu_info_weight": args.hmem_mu_info_weight if policy in MU_POLICIES else "",
                    "hmem_mu_recency_weight": args.hmem_mu_recency_weight if policy in MU_POLICIES else "",
                    "direct_nli_model": args.direct_nli_model if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_cache_dir": (args.direct_nli_cache_dir or str(Path(args.output) / "direct_nli_cache")) if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_batch_size": args.direct_nli_batch_size if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_device": args.direct_nli_device if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_max_length": args.direct_nli_max_length if policy in DIRECT_NLI_POLICIES else "",
                    "direct_nli_local_files_only": args.direct_nli_local_files_only if policy in DIRECT_NLI_POLICIES else "",
                    "use_llm_relation_judge": args.use_llm_relation_judge if policy in RELATION_JUDGE_POLICIES else False,
                    "relation_judge_max_tokens": args.relation_judge_max_tokens if policy in RELATION_JUDGE_POLICIES else 0,
                    "top_k": args.top_k,
                    "retrieval_threshold": args.retrieval_threshold,
                    "api_key_env": args.api_key_env,
                    "api_key_file": args.api_key_file,
                    "api_key_present": base.api_key_available(args.api_key_env, args.api_key_file),
                    "mem0": {
                        "repo_path": args.mem0_repo,
                        "commit": mem0_commit(Path(args.mem0_repo)),
                        "package_version": mem0_package_version(),
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        for sample in data:
            status = prune_and_retrieve_one(method, sample, args, relation_judge_client=relation_judge_client)
            print(base.jdump(status), flush=True)
    merge_method_outputs(root, methods)


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def percentile(vals: list[float], q: float) -> float:
    clean = sorted(v for v in vals if isinstance(v, (int, float)))
    if not clean:
        return 0.0
    if len(clean) == 1:
        return float(clean[0])
    pos = (len(clean) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(clean) - 1)
    frac = pos - lo
    return float(clean[lo] * (1.0 - frac) + clean[hi] * frac)


def mean_key(rows: list[dict[str, Any]], key: str) -> float:
    return mean([as_float(r.get(key), 0.0) for r in rows])


def group_rows(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key, "other") or "other"), []).append(row)
    return groups


def approx_memory_tokens_from_action(action: dict[str, Any]) -> int:
    return base.approx_tokens(str(action.get("memory_text", "")))


def tex_num(value: Any, digits: int = 3) -> str:
    if value in {"", None, "PENDING_LLM"}:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    for row in rows:
        for key in row:
            if key not in cols:
                cols.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def summarize_external(args: argparse.Namespace, methods: list[str]) -> dict[str, Any]:
    root = Path(args.output)
    summary = root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    qa_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []
    eff_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    qa_by_category_rows: list[dict[str, Any]] = []
    retrieval_by_category_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    paper_rows: list[dict[str, Any]] = []
    statuses: dict[str, Any] = {}
    for method in methods:
        mdir = root / method
        retrieval = base.read_jsonl(mdir / "retrieval_final.jsonl")
        judges = base.read_jsonl(mdir / "judge_outputs.jsonl")
        errors = base.read_jsonl(mdir / "errors.jsonl")
        actions = base.read_jsonl(mdir / "external_prune_actions.jsonl")
        snaps = base.read_jsonl(mdir / "graph_snapshots.jsonl")
        relations = base.read_jsonl(mdir / "relation_pair_logs.jsonl")
        policy = method_policy(method)
        relation_classifier = relation_classifier_name(policy)
        used_nli_proxy = policy in HMEM_RELATION_POLICIES and any(str(r.get("relation_source", "")) == "nli_proxy" for r in relations)
        first_action = actions[0] if actions else {}
        equivalence_group = str(first_action.get("equivalence_group") or (snaps[0].get("equivalence_group") if snaps else "") or "")
        proxy_baseline = bool(
            first_action.get(
                "proxy_baseline",
                snaps[0].get("proxy_baseline", policy not in NON_PROXY_POLICIES)
                if snaps
                else policy not in NON_PROXY_POLICIES,
            )
        )
        retrieval_qids = {str(r.get("question_id")) for r in retrieval}
        judge_qids = {str(j.get("question_id")) for j in judges}
        complete_qa = bool(retrieval_qids) and retrieval_qids <= judge_qids

        label = method_label(method)
        if judges:
            bycat: dict[str, list[int]] = {}
            byerr: dict[str, int] = {}
            for j in judges:
                v = 1 if j.get("judge_correct") else 0
                bycat.setdefault(str(j.get("category", "other")), []).append(v)
                if not v:
                    err = str(j.get("error_type", "other"))
                    byerr[err] = byerr.get(err, 0) + 1
            row: dict[str, Any] = {
                "method": label,
                "overall_accuracy": mean([1 if j.get("judge_correct") else 0 for j in judges]),
                "num_questions": len(judges),
                "complete_qa": complete_qa,
                "answer_model": args.chat_model,
                "judge_model": args.chat_model,
            }
            row.update({f"acc_{k}": mean(v) for k, v in bycat.items()})
            row.update({f"err_{k}": v / len(judges) for k, v in byerr.items()})
            for cat, vals in sorted(bycat.items()):
                cat_judges = [j for j in judges if str(j.get("category", "other")) == cat]
                qa_by_category_rows.append(
                    {
                        "method": label,
                        "category": cat,
                        "accuracy": mean(vals),
                        "num_questions": len(vals),
                        "error_missing_evidence": sum(1 for j in cat_judges if j.get("error_type") == "missing_evidence") / max(1, len(cat_judges)),
                        "error_stale_memory": sum(1 for j in cat_judges if j.get("error_type") == "stale_memory") / max(1, len(cat_judges)),
                        "error_temporal_error": sum(1 for j in cat_judges if j.get("error_type") == "temporal_error") / max(1, len(cat_judges)),
                        "error_hallucination": sum(1 for j in cat_judges if j.get("error_type") == "hallucination") / max(1, len(cat_judges)),
                        "error_other": sum(1 for j in cat_judges if j.get("error_type", "other") == "other") / max(1, len(cat_judges)),
                    }
                )
        else:
            row = {
                "method": label,
                "overall_accuracy": "PENDING_LLM",
                "num_questions": 0,
                "complete_qa": False,
                "answer_model": args.chat_model,
                "judge_model": args.chat_model,
            }
        qa_rows.append(row)

        retrieval_latencies = [as_float(r.get("retrieval_latency_ms"), 0.0) for r in retrieval]
        rerank_latencies = [as_float(r.get("rerank_latency_ms"), 0.0) for r in retrieval]
        retrieval_row = {
            "method": label,
            "evidence_survival@B": mean([as_float(r.get("evidence_survival@B", r.get("evidence_survival", 0)), 0.0) for r in retrieval]),
            "recall@5": mean_key(retrieval, "recall@5"),
            "recall@10": mean_key(retrieval, "recall@10"),
            "mrr": mean_key(retrieval, "mrr"),
            "gold_overlap": mean_key(retrieval, "gold_overlap"),
            "stale_hit@10": mean_key(retrieval, "stale_hit@10"),
            "stale_rate@10": mean_key(retrieval, "stale_rate@10"),
            "stale_marker@10": mean_key(retrieval, "stale_marker@10"),
            "stale_marker_rate@10": mean_key(retrieval, "stale_marker_rate@10"),
            "hmem_v4_rerank_enabled": int(any(bool(r.get("hmem_v4_rerank_enabled")) for r in retrieval)),
            "hmem_v4_rerank_schema": HMEM_EMBEDDING_HYBRID_MU_SCHEMA if any(bool(r.get("hmem_v4_rerank_enabled")) for r in retrieval) else "",
            "query_intent_schema": QUERY_INTENT_GATE_SCHEMA if any(bool(r.get("hmem_v4_rerank_enabled")) for r in retrieval) else "",
            "query_excitation_gate_rate": mean_key(retrieval, "query_excitation_gate"),
            "query_temporal_cue_rate": mean_key(retrieval, "query_temporal_cue"),
            "query_compositional_cue_rate": mean_key(retrieval, "query_compositional_cue"),
            "overfetch_pool_size_mean": mean_key(retrieval, "overfetch_pool_size"),
            "top_k_redundancy_mean@10": mean_key(retrieval, "top_k_redundancy_mean@10"),
            "top_k_redundancy_max@10": mean_key(retrieval, "top_k_redundancy_max@10"),
            "top_k_stale_update_risk_mean@10": mean_key(retrieval, "top_k_stale_update_risk_mean@10"),
            "top_k_stale_update_risk_max@10": mean_key(retrieval, "top_k_stale_update_risk_max@10"),
            "top_k_stale_update_risk_hit@10": mean_key(retrieval, "top_k_stale_update_risk_hit@10"),
            "rerank_score_mean": mean_key(retrieval, "rerank_score_mean"),
            "rerank_mem0_norm_mean": mean_key(retrieval, "rerank_mem0_norm_mean"),
            "rerank_positive_pressure_mean": mean_key(retrieval, "rerank_positive_pressure_mean"),
            "rerank_positive_pressure_used_mean": mean_key(retrieval, "rerank_positive_pressure_used_mean"),
            "rerank_relation_excite_prior_mean": mean_key(retrieval, "rerank_relation_excite_prior_mean"),
            "rerank_relation_excite_prior_used_mean": mean_key(retrieval, "rerank_relation_excite_prior_used_mean"),
            "rerank_mu_mean": mean_key(retrieval, "rerank_mu_mean"),
            "rerank_negative_pressure_mean": mean_key(retrieval, "rerank_negative_pressure_mean"),
            "rerank_negative_pressure_used_mean": mean_key(retrieval, "rerank_negative_pressure_used_mean"),
            "rerank_redundancy_used_mean": mean_key(retrieval, "rerank_redundancy_used_mean"),
            "rerank_stale_update_risk_used_mean": mean_key(retrieval, "rerank_stale_update_risk_used_mean"),
            "retrieval_latency_mean_ms": mean(retrieval_latencies),
            "retrieval_latency_p50_ms": percentile(retrieval_latencies, 0.50),
            "retrieval_latency_p95_ms": percentile(retrieval_latencies, 0.95),
            "rerank_latency_mean_ms": mean(rerank_latencies),
            "rerank_latency_p95_ms": percentile(rerank_latencies, 0.95),
            "num_questions": len(retrieval),
        }
        retrieval_rows.append(retrieval_row)
        for cat, cat_rows in sorted(group_rows(retrieval, "category").items()):
            cat_lat = [as_float(r.get("retrieval_latency_ms"), 0.0) for r in cat_rows]
            retrieval_by_category_rows.append(
                {
                    "method": label,
                    "category": cat,
                    "evidence_survival@B": mean([as_float(r.get("evidence_survival@B", r.get("evidence_survival", 0)), 0.0) for r in cat_rows]),
                    "recall@5": mean_key(cat_rows, "recall@5"),
                    "recall@10": mean_key(cat_rows, "recall@10"),
                    "mrr": mean_key(cat_rows, "mrr"),
                    "gold_overlap": mean_key(cat_rows, "gold_overlap"),
                    "stale_hit@10": mean_key(cat_rows, "stale_hit@10"),
                    "stale_marker@10": mean_key(cat_rows, "stale_marker@10"),
                    "query_excitation_gate_rate": mean_key(cat_rows, "query_excitation_gate"),
                    "top_k_redundancy_mean@10": mean_key(cat_rows, "top_k_redundancy_mean@10"),
                    "top_k_stale_update_risk_mean@10": mean_key(cat_rows, "top_k_stale_update_risk_mean@10"),
                    "retrieval_latency_mean_ms": mean(cat_lat),
                    "num_questions": len(cat_rows),
                }
            )

        memory_row = {
            "method": label,
            "avg_active_memories": mean([as_float(s.get("num_memories"), 0.0) for s in snaps]),
            "max_active_memories": max([int(as_float(s.get("num_memories"), 0.0)) for s in snaps] or [0]),
            "avg_active_tokens": mean([as_float(s.get("memory_bank_tokens"), 0.0) for s in snaps]),
            "avg_source_unbounded_memories": mean([as_float(s.get("source_unbounded_memories"), 0.0) for s in snaps]),
            "deleted_memories": sum(int(as_float(s.get("deleted_memories"), 0.0)) for s in snaps),
            "rank_latency_mean_ms": mean([as_float(s.get("rank_latency_ms"), 0.0) for s in snaps]),
            "rank_ms_per_source_memory": mean([as_float(s.get("rank_ms_per_source_memory"), 0.0) for s in snaps]),
            "rank_ms_per_retained_memory": mean([as_float(s.get("rank_ms_per_retained_memory"), 0.0) for s in snaps]),
            "budget": args.memory_budget,
            "budget_policy": policy,
            "proxy_baseline": proxy_baseline,
            "equivalence_group": equivalence_group,
        }
        memory_rows.append(memory_row)

        kept_actions = [a for a in actions if bool(a.get("keep"))]
        deleted_actions = [a for a in actions if not bool(a.get("keep"))]
        score_vals = [as_float(a.get("budget_score"), 0.0) for a in actions]
        kept_scores = [as_float(a.get("budget_score"), 0.0) for a in kept_actions]
        deleted_scores = [as_float(a.get("budget_score"), 0.0) for a in deleted_actions]
        action_rows.append(
            {
                "method": label,
                "num_actions": len(actions),
                "kept_actions": len(kept_actions),
                "deleted_actions": len(deleted_actions),
                "keep_rate": len(kept_actions) / max(1, len(actions)),
                "budget_score_mean": mean(score_vals),
                "budget_score_p10": percentile(score_vals, 0.10),
                "budget_score_p50": percentile(score_vals, 0.50),
                "budget_score_p90": percentile(score_vals, 0.90),
                "kept_budget_score_mean": mean(kept_scores),
                "deleted_budget_score_mean": mean(deleted_scores),
                "kept_memory_tokens_mean": mean([approx_memory_tokens_from_action(a) for a in kept_actions]),
                "deleted_memory_tokens_mean": mean([approx_memory_tokens_from_action(a) for a in deleted_actions]),
                "delete_error_count": sum(1 for a in deleted_actions if str(a.get("delete_status")) == "error"),
                "proxy_baseline": proxy_baseline,
                "equivalence_group": equivalence_group,
            }
        )

        cluster_actions = [a for a in actions if "cluster_id" in a]
        if cluster_actions:
            cluster_meta: dict[tuple[str, str], dict[str, Any]] = {}
            for action in cluster_actions:
                key = (str(action.get("conversation_id", "")), str(action.get("cluster_id", "")))
                cluster_meta.setdefault(key, action)
            kept_cluster_keys = {
                (str(action.get("conversation_id", "")), str(action.get("cluster_id", "")))
                for action in cluster_actions
                if bool(action.get("keep"))
            }
            singleton_keys = {
                key
                for key, action in cluster_meta.items()
                if int(as_float(action.get("cluster_size"), 0.0)) == 1
            }
            conversations = sorted({key[0] for key in cluster_meta})
            retained_per_conv = []
            source_per_conv = []
            over_budget_per_conv = []
            for conv in conversations:
                conv_keys = {key for key in cluster_meta if key[0] == conv}
                source_per_conv.append(float(len(conv_keys)))
                retained_per_conv.append(float(len(conv_keys & kept_cluster_keys)))
                over_budget_per_conv.append(
                    1.0
                    if any(bool(action.get("cluster_over_budget")) for key, action in cluster_meta.items() if key[0] == conv)
                    else 0.0
                )
            duplicate_suppressed = [a for a in cluster_actions if bool(a.get("duplicate_suppressed"))]
            update_suppressed = [a for a in cluster_actions if bool(a.get("update_suppressed"))]
            cluster_rows.append(
                {
                    "method": label,
                    "cluster_count": len(cluster_meta),
                    "retained_cluster_count": len(kept_cluster_keys),
                    "cluster_coverage_rate": len(kept_cluster_keys) / max(1, len(cluster_meta)),
                    "source_clusters_mean_per_conversation": mean(source_per_conv),
                    "retained_clusters_mean_per_conversation": mean(retained_per_conv),
                    "singleton_cluster_count": len(singleton_keys),
                    "singleton_kept_count": len(singleton_keys & kept_cluster_keys),
                    "singleton_kept_rate": len(singleton_keys & kept_cluster_keys) / max(1, len(singleton_keys)),
                    "cluster_over_budget_conversation_rate": mean(over_budget_per_conv),
                    "cluster_size_mean": mean([as_float(a.get("cluster_size"), 0.0) for a in cluster_meta.values()]),
                    "cluster_size_max": max([int(as_float(a.get("cluster_size"), 0.0)) for a in cluster_meta.values()] or [0]),
                    "cluster_quota_mean": mean([as_float(a.get("cluster_quota"), 0.0) for a in cluster_meta.values()]),
                    "duplicate_suppressed_count": len(duplicate_suppressed),
                    "duplicate_suppressed_rate": len(duplicate_suppressed) / max(1, len(cluster_actions)),
                    "duplicate_suppressed_kept_count": sum(1 for a in duplicate_suppressed if bool(a.get("keep"))),
                    "update_suppressed_count": len(update_suppressed),
                    "update_suppressed_rate": len(update_suppressed) / max(1, len(cluster_actions)),
                    "update_suppressed_kept_count": sum(1 for a in update_suppressed if bool(a.get("keep"))),
                }
            )

        feature_values: dict[str, dict[str, list[float]]] = {}
        for action in actions:
            features = action.get("baseline_features")
            if not isinstance(features, dict):
                continue
            bucket = "kept" if bool(action.get("keep")) else "deleted"
            for name, value in features.items():
                feature_values.setdefault(str(name), {"all": [], "kept": [], "deleted": []})
                val = as_float(value, 0.0)
                feature_values[str(name)]["all"].append(val)
                feature_values[str(name)][bucket].append(val)
        for name, vals in sorted(feature_values.items()):
            feature_rows.append(
                {
                    "method": label,
                    "feature": name,
                    "all_mean": mean(vals["all"]),
                    "kept_mean": mean(vals["kept"]),
                    "deleted_mean": mean(vals["deleted"]),
                    "kept_minus_deleted": mean(vals["kept"]) - mean(vals["deleted"]),
                    "all_p10": percentile(vals["all"], 0.10),
                    "all_p90": percentile(vals["all"], 0.90),
                }
            )

        rel_counter = Counter(str(r.get("final_relation", "")) for r in relations)
        src_counter = Counter(str(r.get("relation_source", "")) for r in relations)
        nrel = len(relations)
        relation_rows.append(
            {
                "method": label,
                "pair_count": nrel,
                "relation_classifier": relation_classifier,
                "rule_pct": src_counter.get("rule", 0) / nrel if nrel else 0,
                "nli_proxy_pct": src_counter.get("nli_proxy", 0) / nrel if nrel else 0,
                "llm_judge_pct": src_counter.get("llm", 0) / nrel if nrel else 0,
                "hf_nli_pct": src_counter.get("hf_nli", 0) / nrel if nrel else 0,
                "proxy_nli_pct": src_counter.get("nli_proxy", 0) / nrel if nrel else 0,
                "reinforce": rel_counter.get("reinforce", 0),
                "contradict": rel_counter.get("contradict", 0),
                "duplicate": rel_counter.get("duplicate", 0),
                "unrelated": rel_counter.get("unrelated", 0),
            }
        )

        lat_rows = base.read_csv_rows(mdir / "latency.csv")
        eff: dict[str, Any] = {"method": label}
        if lat_rows:
            total = 0.0
            by_stage: dict[str, list[float]] = {}
            for lat in lat_rows:
                try:
                    val = float(lat.get("latency_ms", 0) or 0)
                except ValueError:
                    val = 0.0
                total += val
                by_stage.setdefault(str(lat.get("stage", "")), []).append(val)
            eff["total_runtime_ms_sum_of_calls"] = total
            for stage, vals in sorted(by_stage.items()):
                eff[f"{stage}_mean_ms"] = mean(vals)
                eff[f"{stage}_p50_ms"] = percentile(vals, 0.50)
                eff[f"{stage}_p95_ms"] = percentile(vals, 0.95)
                eff[f"{stage}_calls"] = len(vals)
        eff_rows.append(eff)

        update_ms_event = memory_row.get("rank_ms_per_source_memory") or eff.get("rank_mean_ms") or eff.get("delete_mean_ms", "")
        paper_rows.append(
            {
                "method": label,
                "qa_score": row.get("overall_accuracy", ""),
                "evidence_survival@B": retrieval_row.get("evidence_survival@B", ""),
                "recall@10": retrieval_row.get("recall@10", ""),
                "stale_hit@10": retrieval_row.get("stale_hit@10", ""),
                "stale_marker@10": retrieval_row.get("stale_marker@10", ""),
                "top_k_redundancy_mean@10": retrieval_row.get("top_k_redundancy_mean@10", ""),
                "top_k_stale_update_risk_mean@10": retrieval_row.get("top_k_stale_update_risk_mean@10", ""),
                "active_tokens": memory_row.get("avg_active_tokens", ""),
                "update_ms_event": update_ms_event,
                "complete_qa": complete_qa,
                "paper_ready": complete_qa and not errors and bool(judges),
                "proxy_baseline": proxy_baseline,
                "equivalence_group": equivalence_group,
            }
        )

        paper_ready = complete_qa and not errors and bool(judges)
        statuses[method] = {
            "paper_ready": paper_ready,
            "complete_qa": complete_qa,
            "retrieval_questions": len(retrieval_qids),
            "judged_questions": len(judge_qids),
            "errors": len(errors),
            "actions": len(actions),
            "relation_classifier": relation_classifier,
            "nli_proxy_detected": used_nli_proxy,
            "proxy_baseline": proxy_baseline,
            "equivalence_group": equivalence_group,
            "label": label,
        }

    write_csv(summary / "qa_metrics.csv", qa_rows)
    write_csv(summary / "retrieval_metrics.csv", retrieval_rows)
    write_csv(summary / "retrieval_by_category.csv", retrieval_by_category_rows)
    write_csv(summary / "memory_bank_metrics.csv", memory_rows)
    write_csv(summary / "action_metrics.csv", action_rows)
    write_csv(summary / "cluster_metrics.csv", cluster_rows)
    write_csv(summary / "feature_metrics.csv", feature_rows)
    write_csv(summary / "qa_by_category.csv", qa_by_category_rows)
    write_csv(summary / "relation_metrics.csv", relation_rows)
    write_csv(summary / "efficiency_metrics.csv", eff_rows)
    write_csv(summary / "paper_ready_rows.csv", paper_rows)
    tex_lines = [
        f"{r['method']} & {tex_num(r['qa_score'])} &  & {tex_num(r['evidence_survival@B'])} & "
        f"{tex_num(r['recall@10'])} & "
        f"{tex_num(r['active_tokens'], 0)} & {tex_num(r['update_ms_event'])} \\\\"
        for r in paper_rows
    ]
    (summary / "table_locomo_rows.tex").write_text("\n".join(tex_lines) + ("\n" if tex_lines else ""), encoding="utf-8")
    relation_classifiers = sorted({str(v.get("relation_classifier", "")) for v in statuses.values() if v.get("relation_classifier")})
    status = {
        "paper_ready": all(v["paper_ready"] for v in statuses.values()) if statuses else False,
        "methods": statuses,
        "relation_classifier": ",".join(relation_classifiers),
        "nli_proxy_detected": any(v.get("nli_proxy_detected") for v in statuses.values()),
        "memory_budget": args.memory_budget,
        "summary_files": [
            "qa_metrics.csv",
            "qa_by_category.csv",
            "retrieval_metrics.csv",
            "retrieval_by_category.csv",
            "memory_bank_metrics.csv",
            "action_metrics.csv",
            "cluster_metrics.csv",
            "feature_metrics.csv",
            "relation_metrics.csv",
            "efficiency_metrics.csv",
            "paper_ready_rows.csv",
            "table_locomo_rows.tex",
        ],
    }
    (summary / "summary_status.json").write_text(base.jdump(status) + "\n", encoding="utf-8")
    return status


def parse_extra_body(args: argparse.Namespace) -> dict[str, Any]:
    if not args.extra_body_json:
        return {}
    obj = json.loads(args.extra_body_json)
    if not isinstance(obj, dict):
        raise ValueError("--extra-body-json must decode to a JSON object")
    return obj


def run_cached_qa_stage(args: argparse.Namespace, methods: list[str]) -> None:
    extra_body = parse_extra_body(args)
    qa_args = argparse.Namespace(
        root=str(args.output),
        methods=",".join(methods),
        chat_url=args.chat_url,
        chat_model=args.chat_model,
        api_key_env=args.api_key_env,
        api_key_file=args.api_key_file,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        enable_thinking=args.enable_thinking,
        extra_body_json=args.extra_body_json,
        extra_body=extra_body,
        answer_max_tokens=args.answer_max_tokens,
        judge_max_tokens=args.judge_max_tokens,
        max_unique=args.max_unique,
        progress_every=args.progress_every,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        skip_materialize=args.skip_materialize,
        materialize_only=args.materialize_only,
    )
    root = Path(qa_args.root)
    api = cached_qa.ApiClient(
        qa_args.chat_url,
        qa_args.chat_model,
        api_key_env=qa_args.api_key_env,
        api_key_file=qa_args.api_key_file,
        timeout=qa_args.timeout,
        max_retries=qa_args.max_retries,
        retry_sleep=qa_args.retry_sleep,
        enable_thinking=qa_args.enable_thinking,
        extra_body=qa_args.extra_body,
    )
    chat_status = api.check()
    print("chat_status", chat_status, flush=True)
    cached_qa.write_qa_run_metadata(root, methods, qa_args, chat_status=chat_status)
    tasks, unique = cached_qa.collect_tasks(root, methods)
    print(f"remaining_method_questions={len(tasks)}", flush=True)
    if not qa_args.materialize_only:
        print(f"shard={qa_args.shard_index}/{qa_args.num_shards}", flush=True)
        cached_qa.generate_caches(root, tasks, unique, api, qa_args)
    if not qa_args.skip_materialize:
        cached_qa.materialize(root, methods)
        cached_qa.summarize(root, methods)


def build_relation_judge_client(args: argparse.Namespace, methods: list[str]) -> Any | None:
    if not args.use_llm_relation_judge or not any(method_policy(m) in RELATION_JUDGE_POLICIES for m in methods):
        return None
    return cached_qa.ApiClient(
        args.chat_url,
        args.chat_model,
        api_key_env=args.api_key_env,
        api_key_file=args.api_key_file,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        enable_thinking=args.enable_thinking,
        extra_body=parse_extra_body(args),
    )


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-output", default="results/locomo_mem0_official_qwen36_hf")
    ap.add_argument("--output", default="results/locomo_mem0_official_budget160")
    ap.add_argument("--methods", choices=[METHOD], default=METHOD)
    ap.add_argument("--memory-budget", type=int, default=160)
    ap.add_argument("--stage", default="all", choices=["prune-retrieve", "qa", "summarize", "all"])
    ap.add_argument("--data", default="dataset/locomo/locomo10.json")
    ap.add_argument("--limit-conversations", type=int, default=0)
    ap.add_argument("--limit-questions", type=int, default=0)
    ap.add_argument("--conversation-ids", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--get-all-top-k", type=int, default=10000)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--retrieval-threshold", type=float, default=None)

    ap.add_argument("--relation-top-m", type=int, default=8)
    ap.add_argument("--relation-search-top-k", type=int, default=80)
    ap.add_argument("--relation-candidate-backend", choices=["mem0_search", "embedding_hybrid"], default="mem0_search")
    ap.add_argument("--cluster-distance-threshold", type=float, default=0.38)
    ap.add_argument("--cluster-refinement-repair", action="store_true", help="Replace selected general facts with entailing, more detailed records inside the same cluster and session.")
    ap.add_argument("--cluster-adaptive-target-ratio", type=float, default=0.75)
    ap.add_argument("--cluster-adaptive-threshold-min", type=float, default=0.20)
    ap.add_argument("--cluster-adaptive-threshold-max", type=float, default=0.62)
    ap.add_argument("--cluster-adaptive-threshold-steps", type=int, default=7)
    ap.add_argument("--cluster-rare-fact-reserve-ratio", type=float, default=0.30)
    ap.add_argument("--cluster-soft-rare-weight", type=float, default=0.16)
    ap.add_argument("--cluster-soft-coverage-bonus", type=float, default=0.10)
    ap.add_argument("--cluster-soft-repeat-penalty", type=float, default=0.055)
    ap.add_argument("--cluster-soft-redundancy-penalty", type=float, default=0.16)
    ap.add_argument("--embedding-overfetch-k", type=int, default=0, help="0 means reuse --relation-search-top-k.")
    ap.add_argument("--embedding-score-scale", type=float, default=1.0)
    ap.add_argument("--embedding-score-offset", type=float, default=0.09)
    ap.add_argument("--embedding-rerank-semantic-weight", type=float, default=0.70)
    ap.add_argument("--embedding-rerank-lexical-weight", type=float, default=0.20)
    ap.add_argument("--embedding-rerank-entity-weight", type=float, default=0.10)
    ap.add_argument("--hmem-mu-floor", type=float, default=0.02)
    ap.add_argument("--hmem-mu-scale", type=float, default=0.35)
    ap.add_argument("--hmem-mu-cap", type=float, default=0.50)
    ap.add_argument("--hmem-mu-freq-weight", type=float, default=0.35)
    ap.add_argument("--hmem-mu-semantic-weight", type=float, default=0.35)
    ap.add_argument("--hmem-mu-info-weight", type=float, default=0.20)
    ap.add_argument("--hmem-mu-recency-weight", type=float, default=0.10)
    ap.add_argument("--use-llm-relation-judge", action="store_true", help="Use an LLM to classify uncertain memory relations.")
    ap.add_argument("--relation-judge-max-tokens", type=int, default=128)
    ap.add_argument("--direct-nli-model", default="models/nli/cross-encoder__nli-deberta-v3-large")
    ap.add_argument("--direct-nli-cache-dir", default="", help="Default: <output>/direct_nli_cache.")
    ap.add_argument("--direct-nli-batch-size", type=int, default=16)
    ap.add_argument("--direct-nli-device", default="", help="Default: cuda when available, otherwise cpu.")
    ap.add_argument("--direct-nli-max-length", type=int, default=256)
    ap.add_argument("--direct-nli-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    ap.set_defaults(
        allow_proxy_relation=False,
        semantic_neighbor_top_k=8,
        baseline_trace_top_k=8,
        baseline_trace_threshold=0.0,
    )

    ap.add_argument("--mem0-repo", default="")
    ap.add_argument("--mem0-llm-provider", default="")
    ap.add_argument("--mem0-llm-model", default="")
    ap.add_argument("--mem0-llm-base-url", default="")
    ap.add_argument("--mem0-extraction-max-tokens", type=int, default=512)
    ap.add_argument("--mem0-embedder-provider", default="")
    ap.add_argument("--mem0-embed-model", default="")
    ap.add_argument("--mem0-embed-base-url", default="")
    ap.add_argument("--mem0-embed-cache-dir", default="")
    ap.add_argument("--embedding-dims", type=int, default=0)
    ap.add_argument("--hf-local-files-only", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--chat-url", default="")
    ap.add_argument("--chat-model", default="")
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    ap.set_defaults(api_key_file="")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--retry-sleep", type=float, default=2.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--extra-body-json", default="")
    ap.add_argument("--answer-max-tokens", type=int, default=32)
    ap.add_argument("--judge-max-tokens", type=int, default=64)
    ap.add_argument("--max-unique", type=int, default=0)
    ap.add_argument("--progress-every", type=int, default=100)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--skip-materialize", action="store_true")
    ap.add_argument("--materialize-only", action="store_true")
    args = ap.parse_args(argv)

    apply_source_defaults(args)
    methods = [method_name(m, int(args.memory_budget)) for m in args.methods.split(",") if m.strip()]
    relation_judge_client = build_relation_judge_client(args, methods) if args.stage in {"prune-retrieve", "all"} else None

    if args.stage in {"prune-retrieve", "all"}:
        run_prune_retrieve(args, methods, relation_judge_client)
    if args.stage in {"qa", "all"}:
        run_cached_qa_stage(args, methods)
    if args.stage in {"summarize", "all"}:
        status = summarize_external(args, methods)
        print(base.jdump(status), flush=True)
