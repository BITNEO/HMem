#!/usr/bin/env python3
"""Build the source Mem0 memory store for LoCoMo or LongMemEval-S."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hmem_eval.mem0_host import (
    build_mem0_config,
    import_official_memory,
    mem0_commit,
    mem0_package_version,
    redacted_mem0_config,
)


METHOD = "mem0_official"
METHOD_LABEL = "Mem0 official"
QUESTION_CATEGORY = {
    1: "single-hop",
    2: "temporal",
    3: "multi-hop",
    4: "other",
    5: "other",
}


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))[:80] or "unknown"


def approx_tokens(text: str) -> int:
    return max(1, int(len(str(text)) / 4))


def key_hash(parts: Any) -> str:
    return hashlib.sha1(jdump(parts).encode("utf-8")).hexdigest()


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


def load_api_key(api_key_env: str, _api_key_file: str) -> str:
    return os.environ.get(api_key_env, "").strip()


def api_key_available(api_key_env: str, api_key_file: str) -> bool:
    return bool(load_api_key(api_key_env, api_key_file))


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(jdump(obj) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(jdump(row) + "\n")


def ensure_csv(path: Path, fieldnames: list[str]) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()


def append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    ensure_csv(path, fieldnames)
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerow({k: row.get(k, "") for k in fieldnames})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_data(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected LOCOMO list in {path}")
    return data


def session_number(key: str) -> int:
    m = re.fullmatch(r"session_(\d+)", key)
    return int(m.group(1)) if m else 0


def iter_conversation_turns(sample: dict[str, Any]) -> list[dict[str, Any]]:
    conv_id = str(sample.get("sample_id", "unknown"))
    conv = sample.get("conversation", {}) or {}
    rows: list[dict[str, Any]] = []
    session_keys = sorted(
        [k for k, v in conv.items() if re.fullmatch(r"session_\d+", k) and isinstance(v, list)],
        key=session_number,
    )
    for sess_key in session_keys:
        sess_no = session_number(sess_key)
        dt = str(conv.get(f"{sess_key}_date_time", ""))
        for idx, turn in enumerate(conv.get(sess_key) or []):
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker", "")).strip()
            text = str(turn.get("text", "")).strip()
            if not text:
                continue
            turn_id = str(turn.get("dia_id") or f"S{sess_no}:{idx + 1}")
            content = f"At {dt}, {speaker} said: {text}" if dt else f"{speaker} said: {text}"
            rows.append(
                {
                    "conversation_id": conv_id,
                    "session_id": sess_key,
                    "session_index": sess_no,
                    "session_datetime": dt,
                    "turn_id": turn_id,
                    "turn_index": idx,
                    "speaker": speaker,
                    "text": text,
                    "content": content,
                    "created_at_index": sess_no * 1000 + idx,
                }
            )
    return rows


def iter_session_batches(sample: dict[str, Any]) -> list[dict[str, Any]]:
    batches: dict[str, dict[str, Any]] = {}
    for turn in iter_conversation_turns(sample):
        key = turn["session_id"]
        batch = batches.setdefault(
            key,
            {
                "conversation_id": turn["conversation_id"],
                "session_id": turn["session_id"],
                "session_index": turn["session_index"],
                "session_datetime": turn["session_datetime"],
                "turns": [],
            },
        )
        batch["turns"].append(turn)
    return [batches[k] for k in sorted(batches, key=session_number)]


def qa_rows(sample: dict[str, Any], *, limit_questions: int = 0) -> list[dict[str, Any]]:
    conv_id = str(sample.get("sample_id", "unknown"))
    rows = []
    for qi, q in enumerate(sample.get("qa", []) or []):
        if limit_questions and len(rows) >= limit_questions:
            break
        raw_category = q.get("category")
        lookup_category = int(raw_category) if isinstance(raw_category, str) and raw_category.isdigit() else raw_category
        category = QUESTION_CATEGORY.get(lookup_category)
        if category is None:
            category = str(raw_category).strip() if raw_category not in {None, ""} else "other"
        rows.append(
            {
                "conversation_id": conv_id,
                "question_id": f"{conv_id}_q{qi}",
                "question": str(q.get("question", "")),
                "gold_answer": str(q.get("answer", "")),
                "category": category,
                "raw_category": raw_category,
                "evidence": [str(e) for e in (q.get("evidence", []) or [])],
                "adversarial_answer": str(q.get("adversarial_answer", "")),
            }
        )
    return rows


def make_run_metadata(args: argparse.Namespace, methods: list[str] | None = None) -> dict[str, Any]:
    api_key_env = args.api_key_env
    return {
        "stage": "mem0_official_system_baseline",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": METHOD,
        "method_label": METHOD_LABEL,
        "methods": methods or [METHOD],
        "dataset": args.data,
        "top_k": args.top_k,
        "retrieval_threshold": args.retrieval_threshold,
        "ingest_unit": args.ingest_unit,
        "ingest_workers": args.ingest_workers,
        "qa_workers": args.qa_workers,
        "answer_model": args.chat_model,
        "judge_model": args.chat_model,
        "chat_url": redacted_url(args.chat_url),
        "api_key_env": api_key_env,
        "api_key_file": args.api_key_file,
        "api_key_present": api_key_available(api_key_env, args.api_key_file),
        "enable_thinking": args.enable_thinking,
        "mem0": {
            "repo_path": args.mem0_repo,
            "commit": mem0_commit(Path(args.mem0_repo)),
            "package_version": mem0_package_version(),
        },
        "mem0_config": {
            "llm_provider": args.mem0_llm_provider,
            "llm_model": args.mem0_llm_model,
            "llm_base_url": redacted_url(args.mem0_llm_base_url),
            "embedder_provider": args.mem0_embedder_provider,
            "embed_model": args.mem0_embed_model,
            "embed_cache_dir": args.mem0_embed_cache_dir,
            "embedding_dims": args.embedding_dims,
            "infer": True,
        },
    }


def build_memory(args_dict: dict[str, Any], conv_id: str):
    api_key_env = str(args_dict["api_key_env"])
    api_key = load_api_key(api_key_env, str(args_dict.get("api_key_file", "")))
    if not api_key:
        raise RuntimeError(f"Missing {api_key_env}; required for official Mem0 extraction via DashScope")

    store_dir = Path(args_dict["output"]) / METHOD / "stores" / sanitize_id(conv_id)
    store_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = str(store_dir / "mem0_home")
    if args_dict["mem0_embedder_provider"] == "huggingface" and args_dict.get("hf_local_files_only"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    Memory = import_official_memory(Path(args_dict["mem0_repo"]))
    config = build_mem0_config(
        store_dir=store_dir,
        collection_name=f"{METHOD}_{sanitize_id(conv_id)}",
        llm_provider=args_dict["mem0_llm_provider"],
        llm_model=args_dict["mem0_llm_model"],
        llm_base_url=args_dict["mem0_llm_base_url"],
        embedder_provider=args_dict["mem0_embedder_provider"],
        embed_model=args_dict["mem0_embed_model"],
        embed_base_url=args_dict["mem0_embed_base_url"],
        embed_cache_dir=args_dict["mem0_embed_cache_dir"],
        embedding_dims=int(args_dict["embedding_dims"]),
    )
    config["llm"]["config"]["api_key"] = api_key
    config["llm"]["config"]["max_tokens"] = int(args_dict["mem0_extraction_max_tokens"])
    memory = Memory.from_config(config)
    return memory, config, store_dir


def close_memory(memory: Any) -> None:
    stores = [
        getattr(memory, "vector_store", None),
        getattr(memory, "_telemetry_vector_store", None),
        getattr(memory, "_entity_store", None),
    ]
    for store in stores:
        client = getattr(store, "client", None)
        close = getattr(client, "close", None)
        if callable(close):
            close()


def evidence_hit_memory(memory_text: str, metadata: dict[str, Any], evidence: list[str], gold_answer: str) -> bool:
    evidence_ids = {
        str(metadata.get("evidence_id", "")),
        str(metadata.get("turn_id", "")),
        str(metadata.get("source_turn_id", "")),
    }
    if evidence and any(e and e in evidence for e in evidence_ids):
        return True
    # Fallback: match gold answer text in memory text (handles datasets where
    # evidence IDs use a different naming scheme than the memory metadata).
    ans = (gold_answer or "").strip().lower()
    mem = (memory_text or "").lower()
    if ans and len(ans) >= 3 and ans in mem:
        return True
    return False


def compute_retrieval_metrics(final_top_k: list[dict[str, Any]], all_memories: list[dict[str, Any]], q: dict[str, Any]) -> dict[str, Any]:
    evidence = q.get("evidence", []) or []
    gold = str(q.get("gold_answer", ""))

    def hit(row: dict[str, Any]) -> bool:
        return evidence_hit_memory(str(row.get("memory_text", "")), row.get("metadata", {}) or {}, evidence, gold)

    def hit_at(k: int) -> int:
        return int(any(hit(r) for r in final_top_k[:k]))

    rr = 0.0
    for idx, row in enumerate(final_top_k, start=1):
        if hit(row):
            rr = 1.0 / idx
            break
    survival = int(
        any(
            evidence_hit_memory(
                str(r.get("memory") or r.get("memory_text", "")),
                r.get("metadata", {}) or {},
                evidence,
                gold,
            )
            for r in all_memories
        )
    )
    return {
        "evidence_survival": survival,
        "recall@5": hit_at(5),
        "recall@10": hit_at(10),
        "mrr": rr,
        "gold_overlap": 0.0,
    }


def conv_complete(conv_dir: Path, sample: dict[str, Any], limit_questions: int) -> bool:
    expected = len(qa_rows(sample, limit_questions=limit_questions))
    retrieval = read_jsonl(conv_dir / "retrieval_final.jsonl")
    return expected > 0 and len({str(r.get("question_id")) for r in retrieval}) >= expected


def completed_stage_calls(csv_path: Path, stage: str) -> int:
    calls = 0
    for row in read_csv_rows(csv_path):
        if row.get("stage") != stage:
            continue
        try:
            calls += int(float(row.get("calls") or 0))
        except ValueError:
            calls += 0
    return calls


def reset_conv_outputs(root: Path, conv_id: str) -> None:
    method_root = root / METHOD
    shutil.rmtree(method_root / "conversations" / sanitize_id(conv_id), ignore_errors=True)
    shutil.rmtree(method_root / "stores" / sanitize_id(conv_id), ignore_errors=True)


def ingest_one_conversation(task: tuple[int, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    idx, sample, args_dict = task
    root = Path(args_dict["output"])
    conv_id = str(sample.get("sample_id", f"conv_{idx}"))
    conv_dir = root / METHOD / "conversations" / sanitize_id(conv_id)
    store_dir = root / METHOD / "stores" / sanitize_id(conv_id)
    if args_dict.get("overwrite_conversations"):
        reset_conv_outputs(root, conv_id)
    elif conv_complete(conv_dir, sample, int(args_dict.get("limit_questions", 0))):
        return {"conversation_id": conv_id, "status": "skipped_complete"}
    elif conv_dir.exists() and args_dict.get("reset_incomplete_conversations"):
        reset_conv_outputs(root, conv_id)
    elif conv_dir.exists() and not store_dir.exists():
        reset_conv_outputs(root, conv_id)

    conv_dir.mkdir(parents=True, exist_ok=True)
    token_fields = ["method", "conversation_id", "question_id", "stage", "input_tokens", "output_tokens", "calls"]
    latency_fields = ["method", "conversation_id", "question_id", "stage", "latency_ms"]
    extracted_path = conv_dir / "extracted_memories.jsonl"
    retrieval_path = conv_dir / "retrieval_final.jsonl"
    graph_path = conv_dir / "graph_snapshots.jsonl"
    errors_path = conv_dir / "errors.jsonl"
    token_path = conv_dir / "token_usage.csv"
    latency_path = conv_dir / "latency.csv"

    memory = None
    config: dict[str, Any] = {}
    add_calls = 0
    extracted_count = 0
    try:
        memory, config, _store_dir = build_memory(args_dict, conv_id)
        user_id = f"locomo_mem0_official_{sanitize_id(conv_id)}"

        if args_dict["ingest_unit"] == "session":
            units: list[dict[str, Any]] = iter_session_batches(sample)
        else:
            units = iter_conversation_turns(sample)
        if args_dict.get("limit_turns"):
            units = units[: int(args_dict["limit_turns"])]
        done_units = completed_stage_calls(token_path, "mem0_add")

        for unit in units[done_units:]:
            if args_dict["ingest_unit"] == "session":
                turns = unit["turns"]
                messages = [{"role": "user", "content": t["content"]} for t in turns]
                metadata = {
                    "conversation_id": conv_id,
                    "session_id": unit["session_id"],
                    "session_datetime": unit["session_datetime"],
                    "source_turn_ids": ",".join(t["turn_id"] for t in turns),
                    "source_speakers": ",".join(sorted({t["speaker"] for t in turns})),
                    "ingest_unit": "session",
                }
                source_text = "\n".join(t["content"] for t in turns)
                source_turn_id = metadata["source_turn_ids"]
            else:
                messages = [{"role": "user", "content": unit["content"]}]
                metadata = {
                    "conversation_id": conv_id,
                    "session_id": unit["session_id"],
                    "session_datetime": unit["session_datetime"],
                    "turn_id": unit["turn_id"],
                    "evidence_id": unit["turn_id"],
                    "speaker": unit["speaker"],
                    "created_at_index": unit["created_at_index"],
                    "ingest_unit": "turn",
                }
                source_text = unit["content"]
                source_turn_id = unit["turn_id"]

            t0 = now_ms()
            try:
                result = memory.add(messages, user_id=user_id, metadata=metadata, infer=True)
                latency = now_ms() - t0
                add_calls += 1
            except Exception as exc:
                latency = now_ms() - t0
                append_jsonl(
                    errors_path,
                    {
                        "method": METHOD,
                        "conversation_id": conv_id,
                        "stage": "mem0_add",
                        "source_turn_id": source_turn_id,
                        "error": repr(exc),
                    },
                )
                append_csv(latency_path, latency_fields, {"method": METHOD, "conversation_id": conv_id, "stage": "mem0_add_error", "latency_ms": latency})
                continue

            results = list((result or {}).get("results", []))
            input_tok = approx_tokens(source_text)
            output_tok = sum(approx_tokens(str(r.get("memory", ""))) for r in results)
            append_csv(token_path, token_fields, {"method": METHOD, "conversation_id": conv_id, "stage": "mem0_add", "input_tokens": input_tok, "output_tokens": output_tok, "calls": 1})
            append_csv(latency_path, latency_fields, {"method": METHOD, "conversation_id": conv_id, "stage": "mem0_add", "latency_ms": latency})
            for ri, row in enumerate(results):
                extracted_count += 1
                append_jsonl(
                    extracted_path,
                    {
                        "method": METHOD,
                        "conversation_id": conv_id,
                        "source_turn_id": source_turn_id,
                        "memory_id": str(row.get("id", "")),
                        "memory_text": str(row.get("memory", "")),
                        "event": str(row.get("event", "")),
                        "source_text": source_text,
                        "metadata": metadata,
                        "result_index": ri,
                        "official_mem0_result": row,
                        "input_tokens_est": input_tok,
                        "output_tokens_est": approx_tokens(str(row.get("memory", ""))),
                        "latency_ms": latency,
                    },
                )

        all_memories = memory.get_all(filters={"user_id": user_id}, top_k=int(args_dict["get_all_top_k"])).get("results", [])
        graph_path.unlink(missing_ok=True)
        append_jsonl(
            graph_path,
            {
                "method": METHOD,
                "conversation_id": conv_id,
                "num_memories": len(all_memories),
                "memory_bank_tokens": sum(approx_tokens(str(m.get("memory", ""))) for m in all_memories),
                "budget": "unbounded_official_mem0",
            },
        )

        existing_retrieval_qids = {str(r.get("question_id")) for r in read_jsonl(retrieval_path)}
        for q in qa_rows(sample, limit_questions=int(args_dict.get("limit_questions", 0))):
            if q["question_id"] in existing_retrieval_qids:
                continue
            t0 = now_ms()
            try:
                result = memory.search(
                    q["question"],
                    top_k=int(args_dict["top_k"]),
                    filters={"user_id": user_id},
                    threshold=float(args_dict["retrieval_threshold"]),
                    rerank=False,
                )
                latency = now_ms() - t0
                raw_rows = list((result or {}).get("results", []))
            except Exception as exc:
                latency = now_ms() - t0
                raw_rows = []
                append_jsonl(
                    errors_path,
                    {
                        "method": METHOD,
                        "conversation_id": conv_id,
                        "question_id": q["question_id"],
                        "stage": "mem0_search",
                        "error": repr(exc),
                    },
                )
            final_top_k = []
            for rank, item in enumerate(raw_rows, start=1):
                meta = item.get("metadata") or {}
                final_top_k.append(
                    {
                        "memory_id": str(item.get("id", "")),
                        "memory_text": str(item.get("memory", "")),
                        "mem0_rank": rank,
                        "final_rank": rank,
                        "mem0_score": float(item.get("score", 0.0) or 0.0),
                        "metadata": meta,
                    }
                )
            metrics = compute_retrieval_metrics(final_top_k, all_memories, q)
            append_jsonl(
                retrieval_path,
                {
                    "method": METHOD,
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
                    "rerank_latency_ms": 0.0,
                    "stale_hit@10": 0,
                    **metrics,
                },
            )
            existing_retrieval_qids.add(q["question_id"])
            append_csv(latency_path, latency_fields, {"method": METHOD, "conversation_id": conv_id, "question_id": q["question_id"], "stage": "search", "latency_ms": latency})
            append_csv(token_path, token_fields, {"method": METHOD, "conversation_id": conv_id, "question_id": q["question_id"], "stage": "search", "input_tokens": approx_tokens(q["question"]), "output_tokens": 0, "calls": 0})

        (conv_dir / "run_metadata.json").write_text(
            jdump(
                {
                    "method": METHOD,
                    "conversation_id": conv_id,
                    "backend": "official-mem0",
                    "system_level_baseline": True,
                    "controller": "none",
                    "mem0_runtime_config": redacted_mem0_config(config),
                    "add_calls": done_units + add_calls,
                    "resumed_skipped_add_calls": done_units,
                    "extracted_memories": extracted_count,
                    "questions": len(qa_rows(sample, limit_questions=int(args_dict.get("limit_questions", 0)))),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "conversation_id": conv_id,
            "status": "ok",
            "add_calls": done_units + add_calls,
            "resumed_skipped_add_calls": done_units,
            "extracted_memories_new": extracted_count,
        }
    except Exception as exc:
        append_jsonl(
            errors_path,
            {
                "method": METHOD,
                "conversation_id": conv_id,
                "stage": "conversation",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        return {"conversation_id": conv_id, "status": "error", "error": repr(exc)}
    finally:
        if memory is not None:
            close_memory(memory)


def merge_conversation_outputs(root: Path) -> None:
    method_root = root / METHOD
    conv_dirs = sorted((method_root / "conversations").glob("*"))
    jsonl_names = ["extracted_memories.jsonl", "retrieval_final.jsonl", "graph_snapshots.jsonl", "errors.jsonl"]
    csv_names = {
        "token_usage.csv": ["method", "conversation_id", "question_id", "stage", "input_tokens", "output_tokens", "calls"],
        "latency.csv": ["method", "conversation_id", "question_id", "stage", "latency_ms"],
    }
    for name in jsonl_names:
        rows: list[dict[str, Any]] = []
        for conv_dir in conv_dirs:
            rows.extend(read_jsonl(conv_dir / name))
        write_jsonl(method_root / name, rows)
    for name, fields in csv_names.items():
        out = method_root / name
        out.unlink(missing_ok=True)
        ensure_csv(out, fields)
        for conv_dir in conv_dirs:
            for row in read_csv_rows(conv_dir / name):
                append_csv(out, fields, row)


def run_ingest_retrieve(args: argparse.Namespace) -> None:
    data = load_data(Path(args.data))
    if args.conversation_ids:
        wanted = {x.strip() for x in args.conversation_ids.split(",") if x.strip()}
        data = [sample for sample in data if str(sample.get("sample_id", "")) in wanted]
    if args.limit_conversations:
        data = data[: args.limit_conversations]
    root = Path(args.output)
    method_root = root / METHOD
    method_root.mkdir(parents=True, exist_ok=True)
    (method_root / "run_metadata.json").write_text(jdump(make_run_metadata(args)) + "\n", encoding="utf-8")

    args_dict = vars(args).copy()
    tasks = [(idx, sample, args_dict) for idx, sample in enumerate(data)]
    if args.ingest_workers <= 1:
        for task in tasks:
            status = ingest_one_conversation(task)
            print(jdump(status), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.ingest_workers) as ex:
            futures = [ex.submit(ingest_one_conversation, task) for task in tasks]
            for fut in as_completed(futures):
                print(jdump(fut.result()), flush=True)
    merge_conversation_outputs(root)


class ApiClient:
    def __init__(
        self,
        chat_url: str,
        model: str,
        *,
        api_key_env: str,
        timeout: int,
        max_retries: int,
        retry_sleep: float,
        enable_thinking: bool,
        extra_body: dict[str, Any] | None = None,
        answer_max_tokens: int | None = None,
        judge_max_tokens: int | None = None,
        api_key_file: str = "",
    ):
        self.chat_url = chat_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.api_key = load_api_key(api_key_env, api_key_file)
        self.api_key_file = api_key_file
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_sleep = retry_sleep
        self.enable_thinking = enable_thinking
        self.extra_body = extra_body or {}
        self.answer_max_tokens = answer_max_tokens
        self.judge_max_tokens = judge_max_tokens

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def check(self) -> bool:
        try:
            return requests.get(self.chat_url + "/models", headers=self.headers(), timeout=10).ok
        except Exception:
            return False

    def chat(self, messages: list[dict[str, str]], max_tokens: int) -> tuple[str, dict[str, Any], float]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "enable_thinking": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        payload.update(self.extra_body)
        t0 = now_ms()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(
                    self.chat_url + "/chat/completions",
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
                time.sleep(self.retry_sleep * (2**attempt) + random.uniform(0, 0.5))
        assert last_exc is not None
        raise last_exc


def build_answer_prompt(question: str, memories: list[dict[str, Any]]) -> str:
    ctx = "\n".join([f"[{i + 1}] {m.get('memory_text', '')}" for i, m in enumerate(memories)])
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


def parse_judge(text: str, gold: str, pred: str) -> dict[str, Any]:
    """Parse yes/no judge output into structured dict."""
    text_lower = text.strip().lower()
    yes_match = re.search(r"\b(yes)\b", text_lower)
    no_match = re.search(r"\b(no)\b", text_lower)

    if yes_match and no_match:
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
        "reason": text.strip()[:240],
    }


def load_by_qid(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("question_id")): row for row in read_jsonl(path)}


def answer_worker(row: dict[str, Any], api_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    api = ApiClient(**api_args)
    memories = row.get("final_top_k", []) or []
    prompt = build_answer_prompt(str(row.get("question", "")), memories)
    answer, usage, latency = api.chat([{"role": "user", "content": prompt}], int(api_args["answer_max_tokens"]))
    qid = str(row["question_id"])
    answer_prompt = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "prompt": prompt}
    answer_row = {
        "method": METHOD,
        "conversation_id": row.get("conversation_id"),
        "question_id": qid,
        "retrieved_memory_ids": [m.get("memory_id") for m in memories],
        "retrieved_memory_texts": [m.get("memory_text") for m in memories],
        "prompt": prompt,
        "model_answer": answer,
        "gold_answer": row.get("gold_answer", ""),
        "answer_input_tokens": usage.get("prompt_tokens", approx_tokens(prompt)),
        "answer_output_tokens": usage.get("completion_tokens", approx_tokens(answer)),
        "answer_latency_ms": latency,
    }
    token_row = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "stage": "answer", "input_tokens": answer_row["answer_input_tokens"], "output_tokens": answer_row["answer_output_tokens"], "calls": 1}
    latency_row = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "stage": "answer", "latency_ms": latency}
    return answer_prompt, answer_row, token_row, latency_row


def judge_worker(row: dict[str, Any], answer_row: dict[str, Any], api_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    api = ApiClient(**api_args)
    memories = row.get("final_top_k", []) or []
    prompt = build_judge_prompt(
        str(row.get("question", "")),
        str(row.get("gold_answer", "")),
        str(answer_row.get("model_answer", "")),
        memories,
        category=str(row.get("category", "")),
        raw_category=row.get("raw_category"),
        adversarial_answer=str(row.get("adversarial_answer", "")),
    )
    text, usage, latency = api.chat([{"role": "user", "content": prompt}], int(api_args["judge_max_tokens"]))
    judge = parse_judge(text, str(row.get("gold_answer", "")), str(answer_row.get("model_answer", "")))
    qid = str(row["question_id"])
    judge_prompt = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "prompt": prompt}
    judge_row = {
        "method": METHOD,
        "conversation_id": row.get("conversation_id"),
        "question_id": qid,
        "question": row.get("question", ""),
        "gold_answer": row.get("gold_answer", ""),
        "model_answer": answer_row.get("model_answer", ""),
        "judge_score": judge.get("score", 0),
        "judge_correct": bool(judge.get("correct", False)),
        "judge_reason": judge.get("reason", ""),
        "error_type": judge.get("error_type", "other"),
        "category": row.get("category", "other"),
        "judge_raw_text": text,
        "judge_input_tokens": usage.get("prompt_tokens", approx_tokens(prompt)),
        "judge_output_tokens": usage.get("completion_tokens", approx_tokens(str(judge))),
        "judge_latency_ms": latency,
    }
    token_row = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "stage": "judge", "input_tokens": judge_row["judge_input_tokens"], "output_tokens": judge_row["judge_output_tokens"], "calls": 1}
    latency_row = {"method": METHOD, "conversation_id": row.get("conversation_id"), "question_id": qid, "stage": "judge", "latency_ms": latency}
    return judge_prompt, judge_row, token_row, latency_row


def api_args_from_cli(args: argparse.Namespace) -> dict[str, Any]:
    extra_body = {}
    if args.extra_body_json:
        extra_body = json.loads(args.extra_body_json)
        if not isinstance(extra_body, dict):
            raise ValueError("--extra-body-json must decode to a JSON object")
    return {
        "chat_url": args.chat_url.rstrip("/"),
        "model": args.chat_model,
        "api_key_env": args.api_key_env,
        "api_key_file": args.api_key_file,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        "retry_sleep": args.retry_sleep,
        "enable_thinking": args.enable_thinking,
        "extra_body": extra_body,
        "answer_max_tokens": args.answer_max_tokens,
        "judge_max_tokens": args.judge_max_tokens,
    }


def run_qa(args: argparse.Namespace) -> None:
    root = Path(args.output)
    method_root = root / METHOD
    retrieval_rows = read_jsonl(method_root / "retrieval_final.jsonl")
    if args.max_qa_items:
        retrieval_rows = retrieval_rows[: args.max_qa_items]
    if not retrieval_rows:
        raise FileNotFoundError(f"No retrieval rows found at {method_root / 'retrieval_final.jsonl'}")

    api_args = api_args_from_cli(args)
    api = ApiClient(**api_args)
    print(f"chat_status={api.check()} workers={args.qa_workers}", flush=True)

    token_fields = ["method", "conversation_id", "question_id", "stage", "input_tokens", "output_tokens", "calls"]
    latency_fields = ["method", "conversation_id", "question_id", "stage", "latency_ms"]
    answers = load_by_qid(method_root / "answers.jsonl")
    pending_answers = [r for r in retrieval_rows if str(r.get("question_id")) not in answers]
    print(f"answer pending={len(pending_answers)} done={len(answers)}", flush=True)
    if pending_answers:
        with ThreadPoolExecutor(max_workers=args.qa_workers) as ex:
            futures = {ex.submit(answer_worker, row, api_args): row for row in pending_answers}
            for idx, fut in enumerate(as_completed(futures), start=1):
                row = futures[fut]
                qid = str(row.get("question_id"))
                try:
                    answer_prompt, answer_row, token_row, latency_row = fut.result()
                    append_jsonl(method_root / "answer_prompts.jsonl", answer_prompt)
                    append_jsonl(method_root / "answers.jsonl", answer_row)
                    append_csv(method_root / "token_usage.csv", token_fields, token_row)
                    append_csv(method_root / "latency.csv", latency_fields, latency_row)
                    answers[qid] = answer_row
                except Exception as exc:
                    append_jsonl(method_root / "errors.jsonl", {"method": METHOD, "question_id": qid, "stage": "answer", "error": repr(exc)})
                if idx % args.progress_every == 0:
                    print(f"answers completed {idx}/{len(pending_answers)}", flush=True)

    answers = load_by_qid(method_root / "answers.jsonl")
    judges = load_by_qid(method_root / "judge_outputs.jsonl")
    pending_judges = [r for r in retrieval_rows if str(r.get("question_id")) in answers and str(r.get("question_id")) not in judges]
    print(f"judge pending={len(pending_judges)} done={len(judges)}", flush=True)
    if pending_judges:
        with ThreadPoolExecutor(max_workers=args.qa_workers) as ex:
            futures = {ex.submit(judge_worker, row, answers[str(row.get("question_id"))], api_args): row for row in pending_judges}
            for idx, fut in enumerate(as_completed(futures), start=1):
                row = futures[fut]
                qid = str(row.get("question_id"))
                try:
                    judge_prompt, judge_row, token_row, latency_row = fut.result()
                    append_jsonl(method_root / "judge_prompts.jsonl", judge_prompt)
                    append_jsonl(method_root / "judge_outputs.jsonl", judge_row)
                    append_csv(method_root / "token_usage.csv", token_fields, token_row)
                    append_csv(method_root / "latency.csv", latency_fields, latency_row)
                    judges[qid] = judge_row
                except Exception as exc:
                    append_jsonl(method_root / "errors.jsonl", {"method": METHOD, "question_id": qid, "stage": "judge", "error": repr(exc)})
                if idx % args.progress_every == 0:
                    print(f"judges completed {idx}/{len(pending_judges)}", flush=True)


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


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


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.output)
    method_root = root / METHOD
    summary = root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    retrieval = read_jsonl(method_root / "retrieval_final.jsonl")
    judges = read_jsonl(method_root / "judge_outputs.jsonl")
    errors = read_jsonl(method_root / "errors.jsonl")
    retrieval_qids = {str(r.get("question_id")) for r in retrieval}
    judge_qids = {str(j.get("question_id")) for j in judges}
    complete_qa = bool(retrieval_qids) and retrieval_qids <= judge_qids

    if judges:
        correct = [1 if j.get("judge_correct") else 0 for j in judges]
        qa_row: dict[str, Any] = {
            "method": METHOD_LABEL,
            "overall_accuracy": mean(correct),
            "num_questions": len(judges),
            "complete_qa": complete_qa,
            "answer_model": args.chat_model,
            "judge_model": args.chat_model,
        }
        by_cat: dict[str, list[float]] = {}
        by_err: dict[str, int] = {}
        for j in judges:
            by_cat.setdefault(str(j.get("category", "other")), []).append(1 if j.get("judge_correct") else 0)
            if not j.get("judge_correct"):
                err = str(j.get("error_type", "other"))
                by_err[err] = by_err.get(err, 0) + 1
        qa_row.update({f"acc_{k}": mean(v) for k, v in by_cat.items()})
        qa_row.update({f"err_{k}": v / len(judges) for k, v in by_err.items()})
    else:
        qa_row = {
            "method": METHOD_LABEL,
            "overall_accuracy": "PENDING_LLM",
            "num_questions": 0,
            "complete_qa": False,
            "answer_model": args.chat_model,
            "judge_model": args.chat_model,
        }
    write_csv(summary / "qa_metrics.csv", [qa_row])

    retrieval_row = {
        "method": METHOD_LABEL,
        "evidence_survival": mean([float(r.get("evidence_survival", 0) or 0) for r in retrieval]),
        "recall@5": mean([float(r.get("recall@5", 0) or 0) for r in retrieval]),
        "recall@10": mean([float(r.get("recall@10", 0) or 0) for r in retrieval]),
        "mrr": mean([float(r.get("mrr", 0) or 0) for r in retrieval]),
        "gold_overlap": mean([float(r.get("gold_overlap", 0) or 0) for r in retrieval]),
        "stale_hit@10": "NA_system_baseline",
        "num_questions": len(retrieval),
    }
    write_csv(summary / "retrieval_metrics.csv", [retrieval_row])

    snaps = read_jsonl(method_root / "graph_snapshots.jsonl")
    memory_row = {
        "method": METHOD_LABEL,
        "avg_active_memories": mean([float(s.get("num_memories", 0) or 0) for s in snaps]),
        "avg_active_tokens": mean([float(s.get("memory_bank_tokens", 0) or 0) for s in snaps]),
        "max_active_memories": max([int(s.get("num_memories", 0) or 0) for s in snaps] or [0]),
        "budget": "unbounded_official_mem0",
    }
    write_csv(summary / "memory_bank_metrics.csv", [memory_row])

    latency_rows = read_csv_rows(method_root / "latency.csv")
    eff_row: dict[str, Any] = {"method": METHOD_LABEL}
    if latency_rows:
        lat_by_stage: dict[str, list[float]] = {}
        total = 0.0
        for row in latency_rows:
            try:
                val = float(row.get("latency_ms", 0) or 0)
            except ValueError:
                val = 0.0
            total += val
            lat_by_stage.setdefault(str(row.get("stage", "")), []).append(val)
        eff_row["total_runtime_ms_sum_of_calls"] = total
        for stage, vals in sorted(lat_by_stage.items()):
            eff_row[f"{stage}_mean_ms"] = mean(vals)
            eff_row[f"{stage}_calls"] = len(vals)
    write_csv(summary / "efficiency_metrics.csv", [eff_row])

    status = {
        "paper_ready": complete_qa and not errors and bool(judges),
        "complete_qa": complete_qa,
        "retrieval_questions": len(retrieval_qids),
        "judged_questions": len(judge_qids),
        "errors": len(errors),
        "method": METHOD_LABEL,
        "qa_score": qa_row.get("overall_accuracy"),
        "retrieval": retrieval_row,
        "memory_bank": memory_row,
    }
    (summary / "summary_status.json").write_text(jdump(status) + "\n", encoding="utf-8")
    if status["paper_ready"]:
        (summary / "system_level_row.tex").write_text(
            f"{METHOD_LABEL} & Full system & {float(qa_row['overall_accuracy']):.3f} & "
            f"{float(retrieval_row['evidence_survival']):.3f} & Official Mem0; Qwen3.6-35B-A3B; HF embed \\\\\n",
            encoding="utf-8",
        )
    return status


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "ingest-retrieve", "qa", "summarize"])
    ap.add_argument("--data", default="dataset/locomo/locomo10.json")
    ap.add_argument("--output", default="results/locomo_mem0_official_qwen36_hf")
    ap.add_argument("--limit-conversations", type=int, default=0)
    ap.add_argument("--limit-turns", type=int, default=0)
    ap.add_argument("--limit-questions", type=int, default=0)
    ap.add_argument("--max-qa-items", type=int, default=0)
    ap.add_argument("--conversation-ids", default="", help="Comma-separated LOCOMO sample_ids to run, e.g. conv-26,conv-30.")
    ap.add_argument("--overwrite-conversations", action="store_true")
    ap.add_argument("--reset-incomplete-conversations", action="store_true")

    ap.add_argument("--mem0-repo", default="third_party/mem0")
    ap.add_argument("--mem0-llm-provider", default="openai")
    ap.add_argument("--mem0-llm-model", default="qwen3.6-flash")
    ap.add_argument("--mem0-llm-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--mem0-extraction-max-tokens", type=int, default=512)
    ap.add_argument("--mem0-embedder-provider", default="huggingface")
    ap.add_argument("--mem0-embed-model", default="multi-qa-MiniLM-L6-cos-v1")
    ap.add_argument("--mem0-embed-base-url", default="")
    ap.add_argument("--mem0-embed-cache-dir", default="models/embed")
    ap.add_argument("--embedding-dims", type=int, default=384)
    ap.add_argument("--hf-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ingest-unit", default="turn", choices=["turn", "session"])
    ap.add_argument("--ingest-workers", type=int, default=4)
    ap.add_argument("--get-all-top-k", type=int, default=10000)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--retrieval-threshold", type=float, default=0.0)

    ap.add_argument("--chat-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--chat-model", default="qwen3.6-flash")
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    ap.set_defaults(api_key_file="")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--retry-sleep", type=float, default=2.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--extra-body-json", default="")
    ap.add_argument("--answer-max-tokens", type=int, default=32)
    ap.add_argument("--judge-max-tokens", type=int, default=64)
    ap.add_argument("--qa-workers", type=int, default=16)
    ap.add_argument("--progress-every", type=int, default=100)
    args = ap.parse_args(argv)
    args.mem0_llm_base_url = args.mem0_llm_base_url.rstrip("/")
    args.mem0_embed_base_url = args.mem0_embed_base_url.rstrip("/") or None
    args.chat_url = args.chat_url.rstrip("/")

    if args.stage in {"all", "ingest-retrieve"}:
        run_ingest_retrieve(args)
    if args.stage in {"all", "qa"}:
        run_qa(args)
    if args.stage in {"all", "summarize"}:
        status = summarize(args)
        print(jdump(status), flush=True)
