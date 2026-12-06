from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DIRECT_NLI_MODEL = "models/nli/cross-encoder__nli-deberta-v3-large"
DIRECT_NLI_SCHEMA = "direct_deberta_nli_four_way_v1"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _repo_root() / p


def _resolve_model_path(path: str | Path) -> Path:
    p = _resolve_path(path)
    if (p / "config.json").exists():
        return p
    model_roots = [p] if (p / "refs").exists() else sorted(p.glob("models--*"))
    for root in model_roots:
        ref = root / "refs" / "main"
        if not ref.exists():
            continue
        revision = ref.read_text(encoding="utf-8").strip()
        snapshot = root / "snapshots" / revision
        if (snapshot / "config.json").exists():
            return snapshot
    return p


def _jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _hash_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _cache_key(model_id: str, premise: str, hypothesis: str, direction: str) -> str:
    payload = {
        "schema": DIRECT_NLI_SCHEMA,
        "model_id": model_id,
        "premise": premise,
        "hypothesis": hypothesis,
        "direction": direction,
    }
    return hashlib.sha256(_jdump(payload).encode("utf-8")).hexdigest()


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class DirectionalNLIScore:
    contradiction: float
    entailment: float
    neutral: float
    cache_hit: bool
    latency_ms: float

    def as_dict(self, prefix: str) -> dict[str, Any]:
        return {
            f"{prefix}_contradiction_prob": self.contradiction,
            f"{prefix}_entailment_prob": self.entailment,
            f"{prefix}_neutral_prob": self.neutral,
            f"{prefix}_cache_hit": self.cache_hit,
            f"{prefix}_latency_ms": self.latency_ms,
        }


def map_direct_nli_probs(
    *,
    old_to_new: dict[str, float] | DirectionalNLIScore,
    new_to_old: dict[str, float] | DirectionalNLIScore,
    candidate_similarity: float,
) -> tuple[str, float, str]:
    """Map bidirectional 3-way NLI probabilities to H-Mem's 4 relations.

    Priority is intentionally fixed as contradiction > duplicate > reinforce >
    unrelated because contradiction and duplicate have higher controller cost.
    """

    def get(obj: dict[str, float] | DirectionalNLIScore, name: str) -> float:
        if isinstance(obj, DirectionalNLIScore):
            return float(getattr(obj, name))
        return float(obj.get(name, 0.0) or 0.0)

    old_ent = _clip01(get(old_to_new, "entailment"))
    old_con = _clip01(get(old_to_new, "contradiction"))
    new_ent = _clip01(get(new_to_old, "entailment"))
    new_con = _clip01(get(new_to_old, "contradiction"))
    sim = _clip01(candidate_similarity)

    if max(old_con, new_con) >= 0.55:
        return "contradict", max(old_con, new_con), "contradiction>=0.55"
    if old_ent >= 0.70 and new_ent >= 0.70 and sim >= 0.82:
        return "duplicate", max(old_ent, new_ent), "bidirectional_entailment>=0.70_and_similarity>=0.82"
    if max(old_ent, new_ent) >= 0.65:
        return "reinforce", max(old_ent, new_ent), "entailment>=0.65"

    old_neu = _clip01(get(old_to_new, "neutral"))
    new_neu = _clip01(get(new_to_old, "neutral"))
    return "unrelated", max(old_neu, new_neu, 1.0 - max(old_ent, new_ent, old_con, new_con)), "no_direct_nli_threshold"


class DirectNLIScorer:
    def __init__(
        self,
        *,
        model_path: str | Path = DEFAULT_DIRECT_NLI_MODEL,
        cache_path: str | Path,
        cache_jsonl_path: str | Path | None = None,
        batch_size: int = 16,
        device: str = "",
        local_files_only: bool = True,
        max_length: int = 256,
    ) -> None:
        self.model_path = _resolve_model_path(model_path)
        self.model_id = str(self.model_path)
        self.cache_path = Path(cache_path)
        self.cache_jsonl_path = Path(cache_jsonl_path) if cache_jsonl_path else None
        self.batch_size = max(1, int(batch_size))
        self.device_name = str(device or "")
        self.local_files_only = bool(local_files_only)
        self.max_length = max(32, int(max_length))
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._label_index: dict[str, int] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.model_calls = 0
        self.model_pairs = 0
        self.model_latency_ms = 0.0
        self.lookup_latency_ms = 0.0
        self._init_cache()

    def _init_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as con:
            con.execute("pragma journal_mode=wal")
            con.execute(
                """
                create table if not exists nli_scores (
                    cache_key text primary key,
                    schema text not null,
                    model_id text not null,
                    premise_hash text not null,
                    hypothesis_hash text not null,
                    direction text not null,
                    contradiction real not null,
                    entailment real not null,
                    neutral real not null,
                    model_latency_ms real not null,
                    created_at real not null
                )
                """
            )
            con.execute("create index if not exists idx_nli_scores_model on nli_scores(model_id)")
        if self.cache_jsonl_path is not None:
            self.cache_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.cache_path)
        con.execute("pragma journal_mode=wal")
        return con

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        self._torch = torch
        device = self.device_name
        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_name = device
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=self.local_files_only,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path),
            local_files_only=self.local_files_only,
        )
        self._model.to(device)
        self._model.eval()
        id2label = getattr(self._model.config, "id2label", {}) or {}
        labels = {str(v).lower(): int(k) for k, v in id2label.items()}
        self._label_index = {
            "contradiction": next((idx for name, idx in labels.items() if "contrad" in name), 0),
            "entailment": next((idx for name, idx in labels.items() if "entail" in name), 1),
            "neutral": next((idx for name, idx in labels.items() if "neutral" in name), 2),
        }

    def _cache_get(self, con: sqlite3.Connection, key: str) -> tuple[float, float, float] | None:
        row = con.execute(
            "select contradiction, entailment, neutral from nli_scores where cache_key=?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return float(row[0]), float(row[1]), float(row[2])

    def _cache_put_many(
        self,
        con: sqlite3.Connection,
        rows: list[tuple[str, str, str, str, float, float, float, float]],
    ) -> None:
        now = time.time()
        con.executemany(
            """
            insert or replace into nli_scores (
                cache_key, schema, model_id, premise_hash, hypothesis_hash, direction,
                contradiction, entailment, neutral, model_latency_ms, created_at
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    key,
                    DIRECT_NLI_SCHEMA,
                    self.model_id,
                    _hash_text(premise),
                    _hash_text(hypothesis),
                    direction,
                    contradiction,
                    entailment,
                    neutral,
                    latency_ms,
                    now,
                )
                for key, premise, hypothesis, direction, contradiction, entailment, neutral, latency_ms in rows
            ],
        )
        con.commit()
        if self.cache_jsonl_path is not None and rows:
            with self.cache_jsonl_path.open("a", encoding="utf-8") as f:
                for key, premise, hypothesis, direction, contradiction, entailment, neutral, latency_ms in rows:
                    f.write(
                        json.dumps(
                            {
                                "cache_key": key,
                                "schema": DIRECT_NLI_SCHEMA,
                                "model_id": self.model_id,
                                "premise_hash": _hash_text(premise),
                                "hypothesis_hash": _hash_text(hypothesis),
                                "direction": direction,
                                "contradiction": contradiction,
                                "entailment": entailment,
                                "neutral": neutral,
                                "model_latency_ms": latency_ms,
                                "created_at": now,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    def score_directions(self, items: list[tuple[str, str, str]]) -> list[DirectionalNLIScore]:
        """Score (premise, hypothesis, direction) triples, preserving order."""

        t_lookup = _now_ms()
        outputs: list[DirectionalNLIScore | None] = [None] * len(items)
        misses: list[tuple[int, str, str, str, str]] = []
        with self._connect() as con:
            for idx, (premise, hypothesis, direction) in enumerate(items):
                key = _cache_key(self.model_id, premise, hypothesis, direction)
                cached = self._cache_get(con, key)
                if cached is not None:
                    self.cache_hits += 1
                    outputs[idx] = DirectionalNLIScore(
                        contradiction=cached[0],
                        entailment=cached[1],
                        neutral=cached[2],
                        cache_hit=True,
                        latency_ms=0.0,
                    )
                else:
                    self.cache_misses += 1
                    misses.append((idx, key, premise, hypothesis, direction))

            if misses:
                self._load_model()
                assert self._tokenizer is not None
                assert self._model is not None
                assert self._torch is not None
                rows_to_cache: list[tuple[str, str, str, str, float, float, float, float]] = []
                for start in range(0, len(misses), self.batch_size):
                    batch = misses[start : start + self.batch_size]
                    premises = [x[2] for x in batch]
                    hypotheses = [x[3] for x in batch]
                    t_model = _now_ms()
                    encoded = self._tokenizer(
                        premises,
                        hypotheses,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(self.device_name) for k, v in encoded.items()}
                    with self._torch.inference_mode():
                        logits = self._model(**encoded).logits
                        probs = self._torch.softmax(logits, dim=-1).detach().cpu().tolist()
                    batch_latency = _now_ms() - t_model
                    self.model_calls += 1
                    self.model_pairs += len(batch)
                    self.model_latency_ms += batch_latency
                    per_item_latency = batch_latency / max(1, len(batch))
                    for (idx, key, premise, hypothesis, direction), prob in zip(batch, probs):
                        contradiction = _clip01(prob[self._label_index["contradiction"]])
                        entailment = _clip01(prob[self._label_index["entailment"]])
                        neutral = _clip01(prob[self._label_index["neutral"]])
                        outputs[idx] = DirectionalNLIScore(
                            contradiction=contradiction,
                            entailment=entailment,
                            neutral=neutral,
                            cache_hit=False,
                            latency_ms=per_item_latency,
                        )
                        rows_to_cache.append(
                            (key, premise, hypothesis, direction, contradiction, entailment, neutral, per_item_latency)
                        )
                self._cache_put_many(con, rows_to_cache)
        self.lookup_latency_ms += _now_ms() - t_lookup
        return [x if x is not None else DirectionalNLIScore(0.0, 0.0, 1.0, False, 0.0) for x in outputs]

    def classify_pairs(
        self,
        pairs: list[tuple[str, str, float]],
    ) -> list[dict[str, Any]]:
        """Classify (old_text, new_text, similarity) pairs with bidirectional NLI."""

        directions: list[tuple[str, str, str]] = []
        for old_text, new_text, _sim in pairs:
            directions.append((old_text, new_text, "old_to_new"))
            directions.append((new_text, old_text, "new_to_old"))
        scored = self.score_directions(directions)

        results: list[dict[str, Any]] = []
        for idx, (_old_text, _new_text, sim) in enumerate(pairs):
            old_to_new = scored[2 * idx]
            new_to_old = scored[2 * idx + 1]
            relation, confidence, trigger = map_direct_nli_probs(
                old_to_new=old_to_new,
                new_to_old=new_to_old,
                candidate_similarity=sim,
            )
            max_entailment = max(old_to_new.entailment, new_to_old.entailment)
            max_contradiction = max(old_to_new.contradiction, new_to_old.contradiction)
            max_neutral = max(old_to_new.neutral, new_to_old.neutral)
            results.append(
                {
                    "direct_nli_schema": DIRECT_NLI_SCHEMA,
                    "direct_nli_model": self.model_id,
                    "direct_nli_trigger": trigger,
                    "direct_nli_relation": relation,
                    "direct_nli_confidence": confidence,
                    "direct_nli_candidate_similarity": _clip01(sim),
                    "nli_relation": f"direct_{relation}",
                    "nli_entailment_prob": max_entailment,
                    "nli_contradiction_prob": max_contradiction,
                    "nli_neutral_prob": max_neutral,
                    "old_to_new_entailment_prob": old_to_new.entailment,
                    "old_to_new_contradiction_prob": old_to_new.contradiction,
                    "old_to_new_neutral_prob": old_to_new.neutral,
                    "new_to_old_entailment_prob": new_to_old.entailment,
                    "new_to_old_contradiction_prob": new_to_old.contradiction,
                    "new_to_old_neutral_prob": new_to_old.neutral,
                    "old_to_new_cache_hit": old_to_new.cache_hit,
                    "new_to_old_cache_hit": new_to_old.cache_hit,
                    "direct_nli_direction_latency_ms": old_to_new.latency_ms + new_to_old.latency_ms,
                    "final_relation": relation,
                    "final_confidence": confidence,
                    "relation_source": "hf_nli",
                    "latency_ms": old_to_new.latency_ms + new_to_old.latency_ms,
                    "rule_relation": "direct_nli",
                    "llm_relation": "",
                    "llm_usage": {},
                    "llm_raw_text": "",
                }
            )
        return results

    def stats(self) -> dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "direct_nli_schema": DIRECT_NLI_SCHEMA,
            "direct_nli_model": self.model_id,
            "direct_nli_cache_path": str(self.cache_path),
            "direct_nli_cache_jsonl_path": str(self.cache_jsonl_path or ""),
            "direct_nli_device": self.device_name,
            "direct_nli_batch_size": self.batch_size,
            "direct_nli_max_length": self.max_length,
            "direct_nli_local_files_only": self.local_files_only,
            "direct_nli_cache_hits": self.cache_hits,
            "direct_nli_cache_misses": self.cache_misses,
            "direct_nli_cache_hit_rate": self.cache_hits / total if total else 0.0,
            "direct_nli_model_calls": self.model_calls,
            "direct_nli_model_pairs": self.model_pairs,
            "direct_nli_model_latency_ms": self.model_latency_ms,
            "direct_nli_lookup_latency_ms": self.lookup_latency_ms,
        }


_SCORERS: dict[tuple[str, str, int, str, bool, int], DirectNLIScorer] = {}


def get_direct_nli_scorer(context: dict[str, Any]) -> DirectNLIScorer:
    output = Path(str(context.get("output") or context.get("source_output") or "."))
    cache_dir_value = str(context.get("direct_nli_cache_dir") or "")
    cache_dir = Path(cache_dir_value) if cache_dir_value else output / "direct_nli_cache"
    if not cache_dir.is_absolute():
        cache_dir = _repo_root() / cache_dir
    model_path = str(context.get("direct_nli_model") or DEFAULT_DIRECT_NLI_MODEL)
    batch_size = int(context.get("direct_nli_batch_size") or 16)
    device = str(context.get("direct_nli_device") or "")
    local_files_only = bool(context.get("direct_nli_local_files_only", True))
    max_length = int(context.get("direct_nli_max_length") or 256)
    cache_path = cache_dir / "direct_nli_scores.sqlite"
    key = (str(_resolve_model_path(model_path)), str(cache_path), batch_size, device, local_files_only, max_length)
    scorer = _SCORERS.get(key)
    if scorer is None:
        scorer = DirectNLIScorer(
            model_path=model_path,
            cache_path=cache_path,
            cache_jsonl_path=cache_dir / "direct_nli_scores.jsonl",
            batch_size=batch_size,
            device=device,
            local_files_only=local_files_only,
            max_length=max_length,
        )
        _SCORERS[key] = scorer
    return scorer


def diff_stats(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    delta_keys = {
        "direct_nli_cache_hits",
        "direct_nli_cache_misses",
        "direct_nli_model_calls",
        "direct_nli_model_pairs",
        "direct_nli_model_latency_ms",
        "direct_nli_lookup_latency_ms",
    }
    out: dict[str, Any] = {}
    for key, value in after.items():
        if (
            key in delta_keys
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(before.get(key), (int, float))
            and not isinstance(before.get(key), bool)
        ):
            out[key] = value - before.get(key, 0)
        else:
            out[key] = value
    hits = float(out.get("direct_nli_cache_hits", 0.0) or 0.0)
    misses = float(out.get("direct_nli_cache_misses", 0.0) or 0.0)
    total = hits + misses
    out["direct_nli_cache_hit_rate"] = hits / total if total else 0.0
    return out
