#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import requests

METHODS = ["mem0_default", "hmem_rerank_only", "hmem_update_only", "hmem_no_inhibit", "hmem_full"]
METHOD_LABEL = {
    "mem0_default": "Mem0-default",
    "hmem_rerank_only": "Mem0+H-Mem-Rerank",
    "hmem_update_only": "Mem0+H-Mem-Update",
    "hmem_no_inhibit": "Mem0+H-Mem-NoInhibit",
    "hmem_full": "Mem0+H-Mem-full",
    "mem0_official": "Mem0 official",
    "mem0_fifo_b160": "Mem0 official + FIFO-B160",
    "mem0_hmem_b160": "Mem0 official + H-Mem-B160",
    "mem0_hmem_event_pressure_minimal_mu_b140": "Mem0 official + H-Mem-EventPressureMinimal-Mu-B140",
    "mem0_hmem_event_pressure_minimal_mu_b160": "Mem0 official + H-Mem-EventPressureMinimal-Mu-B160",
    "mem0_hmem_event_pressure_minimal_mu_b320": "Mem0 official + H-Mem-EventPressureMinimal-Mu-B320",
    "mem0_hmem_embedding_hybrid_b160": "Mem0 official + H-Mem-EmbeddingHybrid-B160",
    "mem0_hmem_embedding_hybrid_mu_b160": "Mem0 official + H-Mem-EmbeddingHybrid-Mu-B160",
    "mem0_hmem_embedding_hybrid_mu_b320": "Mem0 official + H-Mem-EmbeddingHybrid-Mu-B320",
    "mem0_lru_b160": "Mem0 official + LRU-B160",
    "mem0_lfu_b160": "Mem0 official + LFU-B160",
    "mem0_lfu_aging_b160": "Mem0 official + LFU-Aging-B160",
    "mem0_exp_decay_b160": "Mem0 official + ExpDecay-B160",
    "mem0_memorybank_ebbinghaus_b160": "Mem0 official + MemoryBank-Ebbinghaus-B160",
    "mem0_powermem_decay_b160": "Mem0 official + PowerMem-style decay-B160",
    "mem0_fademem_decay_b160": "Mem0 official + FadeMem-style adaptive decay-B160",
    "mem0_memoryos_heat_b160": "Mem0 official + MemoryOS-Heat-B160",
    "mem0_semantic_score_b160": "Mem0 official + SemanticScore-B160",
    "mem0_gbdt_retention_b160": "Mem0 official + GBDT-Retention-B160",
}

POLICY_LABEL = {
    "fifo": "FIFO",
    "hmem": "H-Mem",
    "hmem_lambda": "H-Mem-Lambda",
    "hmem_legacy_score": "H-Mem-LegacyScore",
    "hmem_lambda_no_mu": "H-Mem-Lambda-NoMu",
    "hmem_lambda_mu_only": "H-Mem-Lambda-MuOnly",
    "hmem_lambda_no_reactivation": "H-Mem-Lambda-NoReactivation",
    "hmem_lambda_no_preference": "H-Mem-Lambda-NoPreference",
    "hmem_event_pressure_minimal": "H-Mem-EventPressureMinimal",
    "hmem_event_pressure_minimal_mu": "H-Mem-EventPressureMinimal-Mu",
    "hmem_embedding_hybrid": "H-Mem-EmbeddingHybrid",
    "hmem_embedding_hybrid_mu": "H-Mem-EmbeddingHybrid-Mu",
    "hmem_embedding_hybrid_mu_single_scale": "H-Mem-EmbeddingHybrid-Mu-SingleScale",
    "hmem_embedding_hybrid_mu_direct_nli_raw": "H-Mem-EmbeddingHybrid-Mu-DirectNLI-Raw",
    "hmem_embedding_hybrid_mu_direct_nli_calibrated": "H-Mem-EmbeddingHybrid-Mu-DirectNLI-Calibrated",
    "lru": "LRU",
    "lfu": "LFU",
    "lfu_aging": "LFU-Aging",
    "exp_decay": "ExpDecay",
    "memorybank_ebbinghaus": "MemoryBank-Ebbinghaus",
    "powermem_decay": "PowerMem-style decay",
    "fademem_decay": "FadeMem-style adaptive decay",
    "memoryos_heat": "MemoryOS-Heat",
    "semantic_score": "SemanticScore",
    "gbdt_retention": "GBDT-Retention",
    "oracle_utility": "OracleUtility",
}


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def redacted_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except Exception:
        return "[UNPARSEABLE_URL]"
    netloc = parts.hostname or ""
    if parts.port:
        netloc += f":{parts.port}"
    if parts.username or parts.password:
        netloc = "[REDACTED]@" + netloc
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def method_label(method: str) -> str:
    if method in METHOD_LABEL:
        return METHOD_LABEL[method]
    match = re.fullmatch(r"mem0_([a-z0-9_]+)_b(\d+)", method)
    if match and match.group(1) in POLICY_LABEL:
        return f"Mem0 official + {POLICY_LABEL[match.group(1)]}-B{match.group(2)}"
    return method


def load_api_key(api_key_env: str, _api_key_file: str) -> str:
    return os.environ.get(api_key_env, "").strip()


def write_qa_run_metadata(root: Path, methods: list[str], args, *, chat_status: bool) -> None:
    cache_dir = root / "qa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.num_shards <= 1 else f"_shard{args.shard_index}"
    meta = {
        "stage": "qa_cached",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "methods": methods,
        "chat_url": redacted_url(args.chat_url),
        "chat_model": args.chat_model,
        "answer_model": args.chat_model,
        "judge_model": args.chat_model,
        "api_key_env": args.api_key_env,
        "api_key_file": args.api_key_file,
        "api_key_present": bool(load_api_key(args.api_key_env, args.api_key_file)),
        "enable_thinking": args.enable_thinking,
        "extra_body_keys": sorted(args.extra_body.keys()) if getattr(args, "extra_body", None) else [],
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        "answer_max_tokens": args.answer_max_tokens,
        "judge_max_tokens": args.judge_max_tokens,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "materialize_only": args.materialize_only,
        "skip_materialize": args.skip_materialize,
        "chat_status": bool(chat_status),
    }
    (cache_dir / f"qa_run_metadata{suffix}.json").write_text(jdump(meta) + "\n", encoding="utf-8")


def approx_tokens(text: str) -> int:
    return max(1, int(len(str(text)) / 4))


def key_hash(parts: Any) -> str:
    return hashlib.sha1(jdump(parts).encode("utf-8")).hexdigest()


class ApiClient:
    def __init__(
        self,
        chat_url: str,
        model: str,
        *,
        api_key_env: str = "",
        timeout: int = 180,
        max_retries: int = 4,
        retry_sleep: float = 2.0,
        enable_thinking: bool = False,
        extra_body: dict[str, Any] | None = None,
        api_key_file: str = "",
    ):
        self.chat_url = chat_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.api_key_file = api_key_file
        self.api_key = load_api_key(api_key_env, api_key_file)
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_sleep = retry_sleep
        self.enable_thinking = enable_thinking
        self.extra_body = extra_body or {}

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def api_base(self) -> str:
        return self.chat_url if self.chat_url.endswith("/v1") else self.chat_url + "/v1"

    def check(self) -> bool:
        try:
            return requests.get(self.api_base() + "/models", headers=self.headers(), timeout=10).ok
        except Exception:
            return False

    def chat(self, messages: list[dict[str, str]], max_tokens: int) -> tuple[str, dict[str, Any], float]:
        t0 = now_ms()
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "enable_thinking": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        payload.update(self.extra_body)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(
                    self.api_base() + "/chat/completions",
                    headers=self.headers(),
                    json=payload,
                    timeout=self.timeout,
                )
                if r.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                    raise requests.HTTPError(f"{r.status_code} {r.text[:300]}", response=r)
                r.raise_for_status()
                obj = r.json()
                msg = obj["choices"][0]["message"]
                return msg.get("content") or msg.get("reasoning_content") or "", obj.get("usage", {}), now_ms() - t0
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                sleep = self.retry_sleep * (2 ** attempt) + random.uniform(0, 0.5)
                time.sleep(sleep)
        assert last_exc is not None
        raise last_exc


def append_jsonl(path: Path, obj: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(jdump(obj) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(jdump(row) + "\n")


def build_answer_prompt(question: str, memories: list[dict[str, Any]]) -> str:
    ctx = "\n".join([f"[{i+1}] {m['memory_text']}" for i, m in enumerate(memories)])
    return (
        "Answer using only the memories. If unknown, say Unknown. "
        "Return a short answer only, no explanation.\n\n"
        f"Memories:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


# ---------------------------------------------------------------------------
# LoCoMo official judge prompt templates (ICLR 2026)
# ---------------------------------------------------------------------------

_STANDARD_JUDGE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no.\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Model Response: {response}\n"
    "Is the model response correct? Answer yes or no only."
)

_TEMPORAL_JUDGE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. "
    "In addition, do not penalize off-by-one errors for the number of days. If the question "
    "asks for the number of days/weeks/months, etc., and the model makes off-by-one errors "
    "(e.g., predicting 19 days when the answer is 18), the model's response is still correct.\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Model Response: {response}\n"
    "Is the model response correct? Answer yes or no only."
)

_ABSTENTION_JUDGE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. "
    "The model could say that the information is incomplete, or some other information is "
    "given but the asked information is not.\n"
    "Question: {question}\n"
    "Explanation: {answer}\n"
    "Model Response: {response}\n"
    "Does the model correctly identify the question as unanswerable? Answer yes or no only."
)

_EMPTY_GOLD_INDICATORS = frozenset({"", "[]", "None", "none"})


def _is_empty_gold(gold: str) -> bool:
    return gold.strip() in _EMPTY_GOLD_INDICATORS


def build_judge_prompt(
    question: str,
    gold: str,
    pred: str,
    memories: list[dict[str, Any]],
    *,
    category: str = "",
    raw_category: Any = None,
    adversarial_answer: str = "",
) -> str:
    """Select the LoCoMo-official judge template based on question category."""
    if _is_empty_gold(gold):
        explanation = adversarial_answer or "The conversation does not contain the information required to answer this question."
        return _ABSTENTION_JUDGE.format(question=question, answer=explanation, response=pred)

    if category == "temporal" or str(raw_category) == "2":
        return _TEMPORAL_JUDGE.format(question=question, answer=gold, response=pred)

    return _STANDARD_JUDGE.format(question=question, answer=gold, response=pred)


def parse_judge(txt: str, gold: str, pred: str) -> dict[str, Any]:
    """Parse yes/no judge output into structured dict."""
    text_lower = txt.strip().lower()
    # Extract first yes/no answer
    yes_match = re.search(r"\b(yes)\b", text_lower)
    no_match = re.search(r"\b(no)\b", text_lower)

    if yes_match and no_match:
        # Both present: use whichever comes first
        correct = yes_match.start() < no_match.start()
    elif yes_match:
        correct = True
    elif no_match:
        correct = False
    else:
        correct = str(gold).lower() in pred.lower()

    if _is_empty_gold(gold):
        error_type = "unanswerable" if correct else "hallucination"
    elif not correct and pred.strip().lower() in {"unknown", "i don't know", "cannot answer", "not mentioned"}:
        error_type = "missing_evidence"
    elif not correct:
        error_type = "semantic_mismatch"
    else:
        error_type = "semantic_match"

    return {
        "correct": correct,
        "score": 1 if correct else 0,
        "error_type": error_type,
        "reason": txt.strip()[:240],
    }


def existing_done(path: Path) -> set[str]:
    return {str(o.get("question_id")) for o in load_jsonl(path)}


def collect_tasks(root: Path, methods: list[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    tasks = []
    unique: dict[str, dict[str, Any]] = {}
    for method in methods:
        done = existing_done(root / method / "judge_outputs.jsonl")
        for r in load_jsonl(root / method / "retrieval_final.jsonl"):
            qid = str(r["question_id"])
            if qid in done:
                continue
            memories = r.get("final_top_k", [])
            answer_key = key_hash([r.get("question", ""), [m.get("memory_text", "") for m in memories]])
            task = {"method": method, "row": r, "answer_key": answer_key}
            tasks.append(task)
            unique.setdefault(answer_key, {"row": r, "memories": memories})
    return tasks, unique


def load_answer_cache(path: Path) -> dict[str, dict[str, Any]]:
    rows = []
    if path.parent.exists():
        for p in sorted(path.parent.glob("answers_cache*.jsonl")):
            rows.extend(load_jsonl(p))
    return {o["answer_key"]: o for o in rows}


def load_judge_cache(path: Path) -> dict[str, dict[str, Any]]:
    rows = []
    if path.parent.exists():
        for p in sorted(path.parent.glob("judge_cache*.jsonl")):
            rows.extend(load_jsonl(p))
    return {o["judge_key"]: o for o in rows}


def shard_accept(key: str, args) -> bool:
    if args.num_shards <= 1:
        return True
    return int(key[:12], 16) % args.num_shards == args.shard_index


def cache_file(cache_dir: Path, stem: str, args) -> Path:
    if args.num_shards <= 1:
        return cache_dir / f"{stem}.jsonl"
    return cache_dir / f"{stem}_shard{args.shard_index}.jsonl"


def generate_caches(root: Path, tasks: list[dict[str, Any]], unique: dict[str, dict[str, Any]], api: ApiClient, args):
    cache_dir = root / "qa_cache"
    answer_cache_path = cache_file(cache_dir, "answers_cache", args)
    judge_cache_path = cache_file(cache_dir, "judge_cache", args)
    all_answer_cache_path = cache_dir / "answers_cache.jsonl"
    all_judge_cache_path = cache_dir / "judge_cache.jsonl"
    answer_cache = load_answer_cache(all_answer_cache_path)
    judge_cache = load_judge_cache(all_judge_cache_path)
    pending_keys = [k for k in unique if k not in answer_cache and shard_accept(k, args)]
    if args.max_unique:
        pending_keys = pending_keys[:args.max_unique]
    print(f"unique_contexts={len(unique)} answer_cached={len(answer_cache)} answer_run_now={len(pending_keys)}", flush=True)
    for idx, k in enumerate(pending_keys, 1):
        r = unique[k]["row"]
        memories = unique[k]["memories"]
        prompt = build_answer_prompt(r.get("question", ""), memories)
        try:
            answer, usage, lat = api.chat([{"role": "user", "content": prompt}], args.answer_max_tokens)
            obj = {
                "answer_key": k,
                "question": r.get("question", ""),
                "gold_answer": r.get("gold_answer", ""),
                "retrieved_memory_texts": [m.get("memory_text") for m in memories],
                "prompt": prompt,
                "model_answer": answer,
                "usage": usage,
                "latency_ms": lat,
            }
            answer_cache[k] = obj
            append_jsonl(answer_cache_path, obj)
        except Exception as e:
            append_jsonl(cache_dir / "errors.jsonl", {"stage": "answer", "answer_key": k, "error": repr(e)})
        if idx % args.progress_every == 0:
            print(f"answer cache {idx}/{len(pending_keys)}", flush=True)
    answer_cache = load_answer_cache(all_answer_cache_path)
    judge_jobs = []
    seen_judge_keys: set[str] = set()
    for task in tasks:
        k = task["answer_key"]
        ans = answer_cache.get(k)
        if not ans:
            continue
        r = task["row"]
        memories = r.get("final_top_k", [])
        jkey = key_hash([r.get("question", ""), str(r.get("gold_answer", "")), ans.get("model_answer", ""), [m.get("memory_text", "") for m in memories]])
        if jkey in seen_judge_keys:
            continue
        seen_judge_keys.add(jkey)
        if jkey not in judge_cache and shard_accept(jkey, args):
            judge_jobs.append((jkey, k, r, memories, ans))
    if args.max_unique:
        judge_jobs = judge_jobs[:args.max_unique]
    print(f"judge_cached={len(judge_cache)} judge_run_now={len(judge_jobs)}", flush=True)
    for idx, (jkey, k, r, memories, ans) in enumerate(judge_jobs, 1):
        prompt = build_judge_prompt(
            r.get("question", ""),
            str(r.get("gold_answer", "")),
            ans.get("model_answer", ""),
            memories,
            category=str(r.get("category", "")),
            raw_category=r.get("raw_category"),
            adversarial_answer=str(r.get("adversarial_answer", "")),
        )
        try:
            txt, usage, lat = api.chat([{"role": "user", "content": prompt}], args.judge_max_tokens)
            judge = parse_judge(txt, str(r.get("gold_answer", "")), ans.get("model_answer", ""))
            obj = {"judge_key": jkey, "answer_key": k, "judge_text": txt, "judge": judge, "prompt": prompt, "usage": usage, "latency_ms": lat}
            judge_cache[jkey] = obj
            append_jsonl(judge_cache_path, obj)
        except Exception as e:
            append_jsonl(cache_dir / "errors.jsonl", {"stage": "judge", "judge_key": jkey, "answer_key": k, "error": repr(e)})
        if idx % args.progress_every == 0:
            print(f"judge cache {idx}/{len(judge_jobs)}", flush=True)


def materialize(root: Path, methods: list[str]):
    answer_cache = load_answer_cache(root / "qa_cache" / "answers_cache.jsonl")
    judge_cache = load_judge_cache(root / "qa_cache" / "judge_cache.jsonl")
    for method in methods:
        mdir = root / method
        answer_rows = {o.get("question_id"): o for o in load_jsonl(mdir / "answers.jsonl")}
        judge_rows = {o.get("question_id"): o for o in load_jsonl(mdir / "judge_outputs.jsonl")}
        answer_prompts = {o.get("question_id"): o for o in load_jsonl(mdir / "answer_prompts.jsonl")}
        judge_prompts = {o.get("question_id"): o for o in load_jsonl(mdir / "judge_prompts.jsonl")}
        for r in load_jsonl(mdir / "retrieval_final.jsonl"):
            qid = str(r["question_id"])
            if qid in judge_rows:
                continue
            memories = r.get("final_top_k", [])
            akey = key_hash([r.get("question", ""), [m.get("memory_text", "") for m in memories]])
            ans = answer_cache.get(akey)
            if not ans:
                continue
            jkey = key_hash([r.get("question", ""), str(r.get("gold_answer", "")), ans.get("model_answer", ""), [m.get("memory_text", "") for m in memories]])
            jobj = judge_cache.get(jkey)
            if not jobj:
                continue
            answer_prompts[qid] = {"method": method, "conversation_id": r.get("conversation_id"), "question_id": qid, "prompt": ans.get("prompt", "")}
            answer_rows[qid] = {
                "method": method,
                "conversation_id": r.get("conversation_id"),
                "question_id": qid,
                "retrieved_memory_ids": [m.get("memory_id") for m in memories],
                "retrieved_memory_texts": [m.get("memory_text") for m in memories],
                "prompt": ans.get("prompt", ""),
                "model_answer": ans.get("model_answer", ""),
                "gold_answer": r.get("gold_answer", ""),
                "answer_input_tokens": ans.get("usage", {}).get("prompt_tokens", approx_tokens(ans.get("prompt", ""))),
                "answer_output_tokens": ans.get("usage", {}).get("completion_tokens", approx_tokens(ans.get("model_answer", ""))),
                "answer_latency_ms": ans.get("latency_ms", 0),
            }
            judge_prompts[qid] = {"method": method, "conversation_id": r.get("conversation_id"), "question_id": qid, "prompt": jobj.get("prompt", "")}
            judge = jobj.get("judge", {})
            judge_rows[qid] = {
                "method": method,
                "conversation_id": r.get("conversation_id"),
                "question_id": qid,
                "question": r.get("question", ""),
                "gold_answer": r.get("gold_answer", ""),
                "model_answer": ans.get("model_answer", ""),
                "judge_score": judge.get("score", 0),
                "judge_correct": bool(judge.get("correct", False)),
                "judge_reason": judge.get("reason", ""),
                "error_type": judge.get("error_type", "other"),
                "category": r.get("category", "other"),
                "judge_input_tokens": jobj.get("usage", {}).get("prompt_tokens", approx_tokens(jobj.get("prompt", ""))),
                "judge_output_tokens": jobj.get("usage", {}).get("completion_tokens", approx_tokens(str(judge))),
                "judge_latency_ms": jobj.get("latency_ms", 0),
            }
        write_jsonl(mdir / "answer_prompts.jsonl", list(answer_prompts.values()))
        write_jsonl(mdir / "answers.jsonl", list(answer_rows.values()))
        write_jsonl(mdir / "judge_prompts.jsonl", list(judge_prompts.values()))
        write_jsonl(mdir / "judge_outputs.jsonl", list(judge_rows.values()))


def summarize(root: Path, methods: list[str]):
    rows = []
    for method in methods:
        label = method_label(method)
        judges = load_jsonl(root / method / "judge_outputs.jsonl")
        if not judges:
            rows.append({"method": label, "overall_accuracy": "PENDING_LLM", "num_questions": 0})
            continue
        bycat: dict[str, list[int]] = {}
        byerr: dict[str, int] = {}
        for j in judges:
            v = 1 if j.get("judge_correct") else 0
            bycat.setdefault(j.get("category", "other"), []).append(v)
            if not v:
                byerr[j.get("error_type", "other")] = byerr.get(j.get("error_type", "other"), 0) + 1
        row = {
            "method": label,
            "overall_accuracy": sum(1 if j.get("judge_correct") else 0 for j in judges) / len(judges),
            "num_questions": len(judges),
        }
        for k, vals in bycat.items():
            row[f"acc_{k}"] = sum(vals) / len(vals)
        for k, v in byerr.items():
            row[f"err_{k}"] = v / len(judges)
        rows.append(row)
    summary = root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(summary / "qa_metrics.csv", index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    (summary / "qa_progress.md").write_text("# LoCoMo QA Progress\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
