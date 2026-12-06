from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .direct_nli import diff_stats, get_direct_nli_scorer
from .external_budget import BudgetRecord
from .relation_candidates import _entity_tokens, _lexical_tokens


REFINEMENT_SCHEMA = "same_session_directional_entailment_swap_v1"
ENTAILMENT_MIN = 0.90
REVERSE_ENTAILMENT_MAX = 0.10
CONTRADICTION_MAX = 0.10


def compatible_refinement_pair(old: BudgetRecord, new: BudgetRecord) -> bool:
    if old.conversation_id != new.conversation_id or not old.session_id or old.session_id != new.session_id:
        return False
    if (new.created_at_index, new.result_index) <= (old.created_at_index, old.result_index):
        return False
    # Retain explicit dates and quantities even when NLI overlooks a changed value.
    old_anchors = {x for x in _entity_tokens(old.memory_text) if x.startswith(("date:", "month:", "num:"))}
    new_anchors = {x for x in _entity_tokens(new.memory_text) if x.startswith(("date:", "month:", "num:"))}
    if not old_anchors.issubset(new_anchors):
        return False
    return bool(_lexical_tokens(new.memory_text) - _lexical_tokens(old.memory_text))


def repair_retained_representatives(
    records: list[BudgetRecord],
    selected: list[int],
    record_info: dict[str, dict[str, Any]],
    candidate_rows_by_id: dict[str, list[dict[str, Any]]],
    context: dict[str, Any],
    *,
    scorer: Any | None = None,
) -> tuple[list[int], dict[str, Any]]:
    from .cluster_budget_policy import UPDATE_CUE_RE

    original_selected = set(selected)
    index_by_id = {rec.memory_id: idx for idx, rec in enumerate(records)}
    pairs: list[tuple[int, int, float]] = []
    top_m = max(0, int(context.get("relation_top_m", 8)))
    for new_idx, new in enumerate(records):
        if new_idx in original_selected or UPDATE_CUE_RE.search(new.memory_text):
            continue
        for row in candidate_rows_by_id.get(new.memory_id, [])[:top_m]:
            old_idx = index_by_id.get(str(row.get("memory_id") or row.get("id") or ""))
            if old_idx not in original_selected:
                continue
            old = records[old_idx]
            if record_info[old.memory_id]["cluster_id"] != record_info[new.memory_id]["cluster_id"]:
                continue
            if UPDATE_CUE_RE.search(old.memory_text) or not compatible_refinement_pair(old, new):
                continue
            pairs.append((old_idx, new_idx, float(row.get("calibrated_similarity", row.get("score", 0.0)))))

    stats: dict[str, Any] = {
        "refinement_repair_enabled": True,
        "refinement_schema": REFINEMENT_SCHEMA,
        "refinement_candidate_pairs": len(pairs),
        "refinement_accepted_pairs": 0,
        "refinement_swaps": 0,
        "refinement_entailment_min": ENTAILMENT_MIN,
        "refinement_reverse_entailment_max": REVERSE_ENTAILMENT_MAX,
        "refinement_contradiction_max": CONTRADICTION_MAX,
        "refinement_scope": "same_cluster_same_session_newer_record",
        "refinement_score_inheritance": "max_retention_score_only",
    }
    if not pairs:
        return list(selected), stats
    scorer = scorer if scorer is not None else get_direct_nli_scorer(context)
    before = scorer.stats()
    judgments = scorer.classify_pairs([
        (records[old_idx].memory_text, records[new_idx].memory_text, sim)
        for old_idx, new_idx, sim in pairs
    ])
    if len(judgments) != len(pairs):
        raise RuntimeError("Refinement NLI returned an incomplete batch")
    choices: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    log = context.get("log")
    for (old_idx, new_idx, _), judgment in zip(pairs, judgments):
        forward = float(judgment["new_to_old_entailment_prob"])
        reverse = float(judgment["old_to_new_entailment_prob"])
        contradiction = max(float(judgment[f"{direction}_contradiction_prob"]) for direction in ("old_to_new", "new_to_old"))
        accepted = forward >= ENTAILMENT_MIN and reverse <= REVERSE_ENTAILMENT_MAX and contradiction <= CONTRADICTION_MAX
        if accepted:
            choices[old_idx].append((new_idx, judgment))
            stats["refinement_accepted_pairs"] += 1
        if log:
            log("hmem_refinement_pairs", {
                "schema": REFINEMENT_SCHEMA,
                "conversation_id": records[old_idx].conversation_id,
                "old_memory_id": records[old_idx].memory_id,
                "new_memory_id": records[new_idx].memory_id,
                "old_memory_text": records[old_idx].memory_text,
                "new_memory_text": records[new_idx].memory_text,
                "accepted": accepted,
                **judgment,
            })

    result = list(selected)
    selected_set = set(selected)
    for slot, old_idx in enumerate(selected):
        available = [(idx, judgment) for idx, judgment in choices[old_idx] if idx not in selected_set]
        if not available:
            continue
        new_idx, judgment = max(available, key=lambda item: (
            float(record_info[records[item[0]].memory_id]["cluster_score"]),
            float(item[1]["new_to_old_entailment_prob"]),
            -float(item[1]["old_to_new_entailment_prob"]),
            records[item[0]].created_at_index,
            records[item[0]].memory_id,
        ))
        old_info = record_info[records[old_idx].memory_id]
        new_info = record_info[records[new_idx].memory_id]
        inherited_score = max(float(old_info["cluster_score"]), float(new_info["cluster_score"]))
        old_info["refinement_replaced_by"] = records[new_idx].memory_id
        new_info["refinement_replaces"] = records[old_idx].memory_id
        new_info["refinement_retention_score"] = inherited_score
        new_info["refinement_original_retention_score"] = float(new_info["cluster_score"])
        result[slot] = new_idx
        selected_set.remove(old_idx)
        selected_set.add(new_idx)
        stats["refinement_swaps"] += 1
        if log:
            log("hmem_refinement_swaps", {
                "schema": REFINEMENT_SCHEMA,
                "conversation_id": records[old_idx].conversation_id,
                "cluster_id": old_info["cluster_id"],
                "slot": slot,
                "old_memory_id": records[old_idx].memory_id,
                "new_memory_id": records[new_idx].memory_id,
                "old_memory_text": records[old_idx].memory_text,
                "new_memory_text": records[new_idx].memory_text,
                "old_retention_score": old_info["cluster_score"],
                "new_original_retention_score": new_info["cluster_score"],
                "inherited_retention_score": inherited_score,
                **judgment,
            })
    cluster_counts = lambda indices: Counter(record_info[records[idx].memory_id]["cluster_id"] for idx in indices)
    if len(result) != len(set(result)) or cluster_counts(result) != cluster_counts(selected):
        raise RuntimeError("Refinement repair changed the budget or cluster quotas")
    stats.update(diff_stats(scorer.stats(), before))
    return result, stats
