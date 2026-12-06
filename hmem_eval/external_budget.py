"""Memory records and shared helpers for the released H-Mem policies."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from . import METHOD
from .controllers import approx_tokens, tokenize

LogFn = Callable[[str, dict[str, Any]], None]


UPDATE_WORDS = re.compile(
    r"\b(moved|changed|instead|actually|no longer|updated|switched|left|stopped|corrected|cancelled|replaced)\b",
    re.I,
)

NEG_WORDS = re.compile(
    r"\b(no longer|not|never|instead|moved|changed|stopped|left|cancelled|corrected|replaced|broke up)\b",
    re.I,
)


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _norm_counter_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


LFU_ACCESS_KEYS = {
    "access",
    "access_count",
    "accesses",
    "read_count",
    "reads",
    "retrieval_count",
    "retrievals",
    "search_count",
    "searches",
    "touch_count",
    "touches",
    "view_count",
    "views",
    "visit_count",
    "visits",
}

LFU_HIT_KEYS = {
    "answer_hit_count",
    "answer_hits",
    "hit",
    "hit_count",
    "hits",
    "qa_hit_count",
    "qa_hits",
    "retrieval_hit_count",
    "retrieval_hits",
    "search_hit_count",
    "search_hits",
}

LFU_UPDATE_KEYS = {
    "edit_count",
    "edits",
    "memory_update_count",
    "update",
    "update_count",
    "updated_count",
    "updates",
}

LFU_LAST_ACTIVITY_KEYS = {
    "access_index",
    "hit_index",
    "last_access_index",
    "last_accessed_index",
    "last_hit_index",
    "last_update_index",
    "last_updated_index",
    "touch_index",
    "updated_at_index",
}

LFU_TRACE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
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


def _max_numeric_field(obj: Any, keys: set[str]) -> float:
    best = 0.0
    if isinstance(obj, dict):
        for key, value in obj.items():
            norm = _norm_counter_key(key)
            if norm in keys:
                best = max(best, safe_float(value, 1.0 if value is True else 0.0))
            if isinstance(value, (dict, list, tuple)):
                best = max(best, _max_numeric_field(value, keys))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            best = max(best, _max_numeric_field(item, keys))
    return best


def _lfu_trace_tokens(text: str) -> set[str]:
    return {
        tok for tok in tokenize(text) if len(tok) > 1 and tok not in LFU_TRACE_STOPWORDS
    }


def _lfu_trace_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap <= 0:
        return 0.0
    return overlap / math.sqrt(float(len(a) * len(b)))


def _lfu_query_text(rec: BudgetRecord) -> str:
    source = (
        str(rec.extracted.get("source_text", ""))
        if isinstance(rec.extracted, dict)
        else ""
    )
    return f"{source}\n{rec.memory_text}".strip()


def _history_event_stats(
    records: list[BudgetRecord], context: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    ids = {rec.memory_id for rec in records}
    stats: dict[str, dict[str, Any]] = {
        mid: {
            "add_count": 0,
            "access_count": 0,
            "hit_count": 0,
            "update_count": 0,
            "last_history_event_seq": -1,
        }
        for mid in ids
    }
    db_candidates: list[Path] = []
    for key in ("history_db",):
        value = context.get(key)
        if value:
            db_candidates.append(Path(str(value)))
    for key in ("target_store", "source_store"):
        value = context.get(key)
        if value:
            db_candidates.append(Path(str(value)) / "history.db")
    history_db = next((path for path in db_candidates if path.exists()), None)
    if history_db is None:
        return stats
    try:
        with sqlite3.connect(history_db) as con:
            rows = list(
                con.execute(
                    "select memory_id, event, created_at, updated_at from history "
                    "where memory_id is not null order by created_at, updated_at, id"
                )
            )
    except Exception:
        return stats
    for seq, (memory_id, event, _created_at, _updated_at) in enumerate(rows):
        mid = str(memory_id or "")
        if mid not in stats:
            continue
        ev = str(event or "").strip().upper()
        if ev in {"ADD", "CREATE", "CREATED", "INSERT", "INSERTED"}:
            stats[mid]["add_count"] += 1
        elif ev in {"UPDATE", "UPDATED", "EDIT", "EDITED", "MERGE", "MERGED"}:
            stats[mid]["update_count"] += 1
        elif ev in {
            "ACCESS",
            "ACCESSED",
            "READ",
            "RETRIEVE",
            "RETRIEVED",
            "SEARCH",
            "TOUCH",
            "TOUCHED",
            "VISIT",
            "VISITED",
        }:
            stats[mid]["access_count"] += 1
        elif ev in {"HIT", "MATCH", "MATCHED"}:
            stats[mid]["hit_count"] += 1
        stats[mid]["last_history_event_seq"] = max(
            int(stats[mid]["last_history_event_seq"]), seq
        )
    return stats


def _lfu_preqa_trace_stats(
    records: list[BudgetRecord], context: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {
        rec.memory_id: {
            "access_count": 0.0,
            "hit_count": 0.0,
            "update_count": 0.0,
            "last_activity": float(rec.order),
        }
        for rec in records
    }
    if not bool(context.get("lfu_enable_preqa_trace", True)):
        return stats

    top_k = max(0, safe_int(context.get("lfu_trace_top_k"), 8))
    if top_k <= 0:
        return stats
    min_similarity = max(0.0, safe_float(context.get("lfu_trace_min_similarity"), 0.05))
    hit_threshold = max(
        min_similarity, safe_float(context.get("lfu_trace_hit_threshold"), 0.18)
    )
    ordered = sorted(records, key=lambda r: (r.order, r.memory_id))
    memory_tokens = {
        rec.memory_id: _lfu_trace_tokens(rec.memory_text) for rec in ordered
    }
    query_tokens = {
        rec.memory_id: _lfu_trace_tokens(_lfu_query_text(rec)) for rec in ordered
    }
    log = _log_fn(context)
    conversation_id = str(
        context.get("conversation_id")
        or (ordered[0].conversation_id if ordered else "")
    )

    prior: list[BudgetRecord] = []
    for rec in ordered:
        qtokens = query_tokens.get(rec.memory_id, set())
        scored: list[tuple[float, BudgetRecord]] = []
        for old in prior:
            sim = _lfu_trace_similarity(
                qtokens, memory_tokens.get(old.memory_id, set())
            )
            if sim >= min_similarity:
                scored.append((sim, old))
        scored.sort(key=lambda item: (-item[0], -item[1].order, item[1].memory_id))
        accessed = scored[:top_k]
        update_like = bool(
            UPDATE_WORDS.search(_lfu_query_text(rec))
            or NEG_WORDS.search(_lfu_query_text(rec))
        )
        for rank, (sim, old) in enumerate(accessed, start=1):
            old_stats = stats[old.memory_id]
            old_stats["access_count"] = float(old_stats.get("access_count", 0.0)) + 1.0
            old_stats["last_activity"] = max(
                float(old_stats.get("last_activity", old.order)), float(rec.order)
            )
            hit = sim >= hit_threshold
            if hit:
                old_stats["hit_count"] = float(old_stats.get("hit_count", 0.0)) + 1.0
                if update_like:
                    old_stats["update_count"] = (
                        float(old_stats.get("update_count", 0.0)) + 1.0
                    )
            if log is not None:
                log(
                    "lfu_trace_logs",
                    {
                        "method": str(context.get("method", "")),
                        "conversation_id": conversation_id or rec.conversation_id,
                        "new_memory_id": rec.memory_id,
                        "old_memory_id": old.memory_id,
                        "new_created_at_index": rec.created_at_index,
                        "old_created_at_index": old.created_at_index,
                        "rank": rank,
                        "similarity": sim,
                        "access": True,
                        "hit": hit,
                        "update": bool(hit and update_like),
                        "trace_source": "preqa_conversation_replay_lexical",
                    },
                )
        prior.append(rec)
    return stats


def _lfu_count_features(
    records: list[BudgetRecord], context: dict[str, Any]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    history = _history_event_stats(records, context)
    trace = _lfu_preqa_trace_stats(records, context)
    features: dict[str, dict[str, float]] = {}
    extras: dict[str, dict[str, Any]] = {}
    for rec in records:
        hist = history.get(rec.memory_id, {})
        replay = trace.get(rec.memory_id, {})
        objs = [
            rec.metadata,
            rec.extracted,
            rec.raw,
            rec.extracted.get("official_mem0_result")
            if isinstance(rec.extracted, dict)
            else {},
        ]
        metadata_access = max(
            (_max_numeric_field(obj, LFU_ACCESS_KEYS) for obj in objs), default=0.0
        )
        metadata_hit = max(
            (_max_numeric_field(obj, LFU_HIT_KEYS) for obj in objs), default=0.0
        )
        metadata_update = max(
            (_max_numeric_field(obj, LFU_UPDATE_KEYS) for obj in objs), default=0.0
        )
        access_count = (
            float(hist.get("access_count", 0.0))
            + float(replay.get("access_count", 0.0))
            + metadata_access
        )
        hit_count = (
            float(hist.get("hit_count", 0.0))
            + float(replay.get("hit_count", 0.0))
            + metadata_hit
        )
        update_count = (
            float(hist.get("update_count", 0.0))
            + float(replay.get("update_count", 0.0))
            + metadata_update
        )
        add_count = max(1.0, float(hist.get("add_count", 0.0)))
        observed_count = access_count + hit_count + update_count
        frequency = max(1.0, add_count + observed_count)
        metadata_activity = max(
            (_max_numeric_field(obj, LFU_LAST_ACTIVITY_KEYS) for obj in objs),
            default=0.0,
        )
        last_activity = max(
            float(rec.order),
            float(replay.get("last_activity", rec.order)),
            metadata_activity,
        )
        features[rec.memory_id] = {
            "lfu_access_count": access_count,
            "lfu_hit_count": hit_count,
            "lfu_update_count": update_count,
            "lfu_insert_count": add_count,
            "lfu_frequency": frequency,
            "lfu_observed_frequency": observed_count,
            "lfu_last_activity_proxy": last_activity,
            "lfu_preqa_trace_access_count": float(replay.get("access_count", 0.0)),
            "lfu_preqa_trace_hit_count": float(replay.get("hit_count", 0.0)),
            "lfu_preqa_trace_update_count": float(replay.get("update_count", 0.0)),
        }
        extras[rec.memory_id] = dict(features[rec.memory_id])
    return features, extras


def normalize_policy(method: str) -> str:
    spec = str(method).strip()
    if spec.startswith("mem0_"):
        spec = spec[5:]
    spec = re.sub(r"_b\d+$", "", spec)
    return spec


def policy_metadata(policy: str) -> dict[str, Any]:
    return {
        "budget_policy": normalize_policy(policy),
        "proxy_baseline": False,
        "equivalence_group": "",
        "leakage_policy": "no_target_qa; no_retrieval_feedback_access_trace",
    }


@dataclass
class BudgetRecord:
    memory_id: str
    memory_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    extracted: dict[str, Any] = field(default_factory=dict)
    conversation_id: str = ""
    session_id: str = ""
    turn_id: str = ""
    evidence_id: str = ""
    source_turn_id: str = ""
    created_at_index: int = 0
    result_index: int = 0
    sequence_index: int = 0

    @property
    def order(self) -> int:
        # Keep multiple extracted facts from the same turn in deterministic order
        # while preserving created_at_index as the public timestamp.
        return self.created_at_index * 1000 + self.result_index


def _memory_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("memory_id") or "")


def _memory_text(row: dict[str, Any]) -> str:
    return str(row.get("memory") or row.get("memory_text") or row.get("text") or "")


def _merge_metadata(
    mem0_row: dict[str, Any], extracted: dict[str, Any]
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if isinstance(extracted.get("metadata"), dict):
        meta.update(extracted["metadata"])
    if isinstance(mem0_row.get("metadata"), dict):
        meta.update(mem0_row["metadata"])
    return meta


def records_from_mem0_rows(
    mem0_rows: list[dict[str, Any]],
    extracted_rows: list[dict[str, Any]],
    *,
    conversation_id: str = "",
) -> list[BudgetRecord]:
    extracted_by_id = {
        _memory_id(row): row for row in extracted_rows if _memory_id(row)
    }
    records: list[BudgetRecord] = []
    for seq, row in enumerate(mem0_rows):
        mid = _memory_id(row)
        if not mid:
            continue
        extracted = extracted_by_id.get(mid, {})
        metadata = _merge_metadata(row, extracted)
        text = _memory_text(row) or str(extracted.get("memory_text", ""))
        created = safe_int(
            metadata.get("created_at_index", extracted.get("created_at_index")),
            default=safe_int(extracted.get("result_index"), seq),
        )
        result_index = safe_int(
            extracted.get("result_index", metadata.get("result_index")), seq
        )
        turn_id = str(
            metadata.get("turn_id")
            or extracted.get("turn_id")
            or extracted.get("source_turn_id")
            or ""
        )
        evidence_id = str(
            metadata.get("evidence_id") or extracted.get("evidence_id") or turn_id
        )
        source_turn_id = str(
            extracted.get("source_turn_id") or metadata.get("source_turn_id") or turn_id
        )
        records.append(
            BudgetRecord(
                memory_id=mid,
                memory_text=text,
                metadata=metadata,
                raw=row,
                extracted=extracted,
                conversation_id=str(
                    metadata.get("conversation_id")
                    or extracted.get("conversation_id")
                    or conversation_id
                ),
                session_id=str(
                    metadata.get("session_id") or extracted.get("session_id") or ""
                ),
                turn_id=turn_id,
                evidence_id=evidence_id,
                source_turn_id=source_turn_id,
                created_at_index=created,
                result_index=result_index,
                sequence_index=seq,
            )
        )
    return sorted(
        records, key=lambda r: (r.created_at_index, r.result_index, r.memory_id)
    )


def load_records_from_memory(
    memory: Any,
    *,
    filters: dict[str, Any],
    extracted_path: Path,
    top_k: int = 10000,
    conversation_id: str = "",
) -> tuple[list[BudgetRecord], list[dict[str, Any]]]:
    mem0_rows = list(
        (memory.get_all(filters=filters, top_k=top_k) or {}).get("results", [])
    )
    extracted_rows = read_jsonl(extracted_path)
    return records_from_mem0_rows(
        mem0_rows, extracted_rows, conversation_id=conversation_id
    ), mem0_rows


def _decision_base(
    method: str, record: BudgetRecord, rank: int, keep: bool, score: float, reason: str
) -> dict[str, Any]:
    return {
        "method": method,
        "memory_id": record.memory_id,
        "memory_text": record.memory_text,
        "created_at_index": record.created_at_index,
        "result_index": record.result_index,
        "turn_id": record.turn_id,
        "evidence_id": record.evidence_id,
        "rank": rank,
        "budget_score": score,
        "keep": keep,
        "action": "KEEP" if keep else "DELETE",
        "reason": reason,
        "metadata": record.metadata,
    }


def _log_fn(context: dict[str, Any]) -> LogFn | None:
    fn = context.get("log")
    return fn if callable(fn) else None


def _feature_map(
    records: list[BudgetRecord],
    *,
    neighbor_top_k: int = 8,
    feature_names: set[str] | None = None,
) -> dict[str, dict[str, float]]:
    if not records:
        return {}
    _ = neighbor_top_k
    wanted = set(feature_names) if feature_names is not None else None
    orders = [r.order for r in records]
    min_order = min(orders)
    max_order = max(orders)
    order_span = max(1.0, float(max_order - min_order))
    max_result_index = max(1, max(r.result_index for r in records))
    turn_counts = Counter(r.turn_id for r in records if r.turn_id)
    session_counts = Counter(r.session_id for r in records if r.session_id)
    max_turn_count = max([1, *turn_counts.values()])
    max_session_count = max([1, *session_counts.values()])

    features: dict[str, dict[str, float]] = {}
    for rec in records:
        recency = (rec.order - min_order) / order_span
        age = 1.0 - recency
        token_count = approx_tokens(rec.memory_text)
        info_norm = min(1.0, math.log1p(token_count) / math.log(64.0))
        turn_count = turn_counts.get(rec.turn_id, 1)
        session_count = session_counts.get(rec.session_id, 1)
        feat = {
            "recency_norm": recency,
            "age_norm": age,
            "info_norm": info_norm,
            "turn_size_norm": math.log1p(turn_count) / math.log1p(max_turn_count),
            "session_size_norm": math.log1p(session_count)
            / math.log1p(max_session_count),
            "has_update": 1.0 if UPDATE_WORDS.search(rec.memory_text) else 0.0,
            "has_negative": 1.0 if NEG_WORDS.search(rec.memory_text) else 0.0,
            "result_index_norm": float(rec.result_index) / float(max_result_index),
        }
        if wanted is not None:
            feat = {name: value for name, value in feat.items() if name in wanted}
        features[rec.memory_id] = feat
    return features


def classify_relation_cascade(
    *,
    new_text: str,
    old_text: str,
    similarity: float,
    use_llm_relation_judge: bool = False,
    llm_relation_client: Any | None = None,
    relation_judge_max_tokens: int = 128,
) -> dict[str, Any]:
    """Classify memory relations with rules, lexical features, and optional LLM scoring."""

    t0 = now_ms()
    rule = "uncertain"
    source = "rule"
    conf = 0.5
    has_update = bool(UPDATE_WORDS.search(new_text))
    has_neg = bool(NEG_WORDS.search(new_text))
    sim = float(similarity)
    if sim < 0.55:
        rule, conf = "unrelated", 0.95
    elif sim > 0.92:
        rule, conf = "duplicate", 0.90
    elif (has_update or has_neg) and sim > 0.62:
        rule, conf = "contradict", 0.86
    elif sim > 0.75:
        rule, conf = "reinforce", 0.74

    nli = ""
    entail_p = contra_p = neutral_p = 0.0
    if rule == "uncertain":
        source = "nli_proxy"
        if has_neg and sim > 0.62:
            nli, contra_p = "contradiction", 0.84
            rule, conf = "contradict", contra_p
        elif sim > 0.68:
            nli, entail_p = "entailment", 0.78
            rule, conf = "reinforce", entail_p
        else:
            nli, neutral_p = "neutral", 0.80
            rule, conf = "unrelated", neutral_p

    llm_relation = ""
    llm_usage: dict[str, Any] = {}
    llm_latency = 0.0
    llm_raw_text = ""
    if (
        use_llm_relation_judge
        and llm_relation_client is not None
        and 0.55 <= sim <= 0.85
        and conf < 0.80
    ):
        prompt = (
            "Classify the relation between two memory items as one of: reinforce, contradict, duplicate, unrelated. "
            "Return compact JSON with relation, confidence, old_memory_stale, reason.\n"
            f"Old memory: {old_text}\nNew memory: {new_text}"
        )
        try:
            txt, usage, llm_latency = llm_relation_client.chat(
                [{"role": "user", "content": prompt}],
                max_tokens=relation_judge_max_tokens,
            )
            llm_raw_text = txt
            llm_usage = usage
            match = re.search(r"(reinforce|contradict|duplicate|unrelated)", txt, re.I)
            if match:
                llm_relation = match.group(1).lower()
                rule = llm_relation
                source = "llm"
                conf = max(conf, 0.82)
        except Exception as exc:
            llm_raw_text = repr(exc)

    return {
        "rule_relation": rule if source == "rule" else "uncertain",
        "nli_relation": nli,
        "nli_entailment_prob": entail_p,
        "nli_contradiction_prob": contra_p,
        "nli_neutral_prob": neutral_p,
        "llm_relation": llm_relation,
        "final_relation": rule,
        "final_confidence": conf,
        "relation_source": source,
        "latency_ms": now_ms() - t0 + llm_latency,
        "llm_usage": llm_usage,
        "llm_raw_text": llm_raw_text,
    }


def rank_records(
    method: str,
    records: list[BudgetRecord],
    budget: int,
    context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run a released controller against an extracted memory bank."""
    if normalize_policy(method) != METHOD:
        raise ValueError(f"Unsupported H-Mem policy: {method}")
    if budget < 1:
        raise ValueError("Memory budget must be positive")

    from .cluster_budget_policy import rank_cluster_budget_records

    return rank_cluster_budget_records(method, records, budget, context)
