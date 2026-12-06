#!/usr/bin/env python3
"""Convert LongMemEval-S to the benchmark conversation and QA schema."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable


TURN_LIST_KEYS = [
    "turns",
    "messages",
    "dialogue",
    "conversation",
    "history",
    "context",
    "haystack",
]
SESSION_LIST_KEYS = [
    "sessions",
    "haystack_sessions",
    "conversation_sessions",
    "dialogue_sessions",
    "histories",
]
QA_LIST_KEYS = [
    "qa",
    "qas",
    "questions",
    "queries",
    "evaluation",
    "eval",
    "question_answers",
]
TEXT_KEYS = ["text", "content", "utterance", "message", "value", "body"]
SPEAKER_KEYS = ["speaker", "role", "author", "name"]
QUESTION_KEYS = ["question", "query", "input", "prompt", "q"]
ANSWER_KEYS = ["answer", "gold_answer", "reference_answer", "reference", "gold", "target", "output", "a"]
EVIDENCE_KEYS = ["evidence", "evidence_ids", "supporting_facts", "supporting_evidence", "memory_ids", "answer_evidence", "answer_session_ids"]
CATEGORY_KEYS = ["category", "question_type", "type", "task", "task_type"]


def load_any(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def iter_records(raw: Any) -> Iterable[dict[str, Any]]:
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                yield item
        return
    if isinstance(raw, dict):
        for key in ["data", "examples", "records", "items", "samples", "conversations"]:
            val = raw.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        yield item
                return
        yield raw


def first_str(obj: dict[str, Any], keys: list[str], default: str = "") -> str:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (int, float)):
            return str(val)
    return default


def flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [flatten_text(v) for v in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        return first_str(value, TEXT_KEYS)
    return ""


def as_turn(item: Any, session_idx: int, turn_idx: int) -> dict[str, Any] | None:
    if isinstance(item, str):
        text = item.strip()
        speaker = "Speaker"
        turn_id = f"D{session_idx}:{turn_idx}"
    elif isinstance(item, dict):
        text = first_str(item, TEXT_KEYS)
        if not text:
            return None
        speaker = first_str(item, SPEAKER_KEYS, default="Speaker")
        turn_id = first_str(item, ["dia_id", "turn_id", "id"], default=f"D{session_idx}:{turn_idx}")
    else:
        return None
    if not text:
        return None
    return {"speaker": speaker, "dia_id": turn_id, "text": text}


def split_transcript(text: str, session_idx: int) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines and text.strip():
        lines = [text.strip()]
    for idx, line in enumerate(lines, start=1):
        speaker = "Speaker"
        content = line
        m = re.match(r"^([^:]{1,80}):\s+(.+)$", line)
        if m:
            speaker, content = m.group(1).strip(), m.group(2).strip()
        turns.append({"speaker": speaker, "dia_id": f"D{session_idx}:{idx}", "text": content})
    return turns


def turns_from_container(container: Any, session_idx: int) -> list[dict[str, Any]]:
    if isinstance(container, str):
        return split_transcript(container, session_idx)
    if isinstance(container, list):
        turns: list[dict[str, Any]] = []
        for idx, item in enumerate(container, start=1):
            turn = as_turn(item, session_idx, idx)
            if turn:
                turns.append(turn)
            elif isinstance(item, dict):
                nested = extract_sessions(item)
                for _date, nested_turns in nested:
                    turns.extend(nested_turns)
        return turns
    if isinstance(container, dict):
        for key in TURN_LIST_KEYS:
            val = container.get(key)
            if isinstance(val, (list, str)):
                return turns_from_container(val, session_idx)
        text = flatten_text(container)
        return split_transcript(text, session_idx) if text else []
    return []


def session_date(container: Any, record: dict[str, Any], session_idx: int) -> str:
    if isinstance(container, dict):
        date = first_str(container, ["date", "time", "timestamp", "datetime", "date_time", "session_date", "session_datetime"])
        if date:
            return date
    for key in [f"session_{session_idx}_date_time", "date", "time", "timestamp", "datetime"]:
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def extract_sessions(record: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    conv = record.get("conversation")
    if isinstance(conv, dict):
        locomo_sessions: list[tuple[str, list[dict[str, Any]]]] = []
        session_keys = sorted(
            [k for k, v in conv.items() if re.fullmatch(r"session_\d+", k) and isinstance(v, list)],
            key=lambda k: int(k.split("_")[1]),
        )
        for key in session_keys:
            idx = int(key.split("_")[1])
            turns = turns_from_container(conv[key], idx)
            locomo_sessions.append((str(conv.get(f"{key}_date_time", "")), turns))
        if locomo_sessions:
            return locomo_sessions

    for key in SESSION_LIST_KEYS:
        val = record.get(key)
        if isinstance(val, list):
            sessions = []
            for idx, session in enumerate(val, start=1):
                sessions.append((session_date(session, record, idx), turns_from_container(session, idx)))
            return [(date, turns) for date, turns in sessions if turns]

    for key in TURN_LIST_KEYS:
        val = record.get(key)
        if isinstance(val, (list, str, dict)):
            turns = turns_from_container(val, 1)
            if turns:
                return [(session_date(val, record, 1), turns)]
    return []


def normalize_category(value: Any) -> str:
    if value is None or value == "":
        return "other"
    if isinstance(value, (int, float)):
        return str(int(value))
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if "temporal" in s or s in {"time", "time_reasoning"}:
        return "temporal"
    if "update" in s or "knowledge" in s:
        return "knowledge_update"
    if "extract" in s or s in {"single_hop"}:
        return "information_extraction"
    if "single" in s:
        return "information_extraction"
    if "multi" in s or "session" in s or "reason" in s:
        return "multi_session_reasoning"
    if "abstain" in s or "unanswerable" in s or s in {"none", "null"}:
        return "abstention"
    return s or "other"


def flatten_evidence(value: Any) -> list[str]:
    out: list[str] = []
    if value is None:
        return out
    if isinstance(value, (str, int, float)):
        return [str(value)]
    if isinstance(value, list):
        for item in value:
            out.extend(flatten_evidence(item))
        return out
    if isinstance(value, dict):
        for key in ["dia_id", "turn_id", "id", "memory_id", "evidence_id"]:
            if key in value:
                out.append(str(value[key]))
        if not out:
            for item in value.values():
                out.extend(flatten_evidence(item))
    return out


def question_answer_pair(item: dict[str, Any], record: dict[str, Any], conv_id: str, idx: int) -> dict[str, Any] | None:
    question = first_str(item, QUESTION_KEYS)
    answer = first_str(item, ANSWER_KEYS)
    if not question:
        return None
    raw_cat = None
    for key in CATEGORY_KEYS:
        if key in item:
            raw_cat = item[key]
            break
    if raw_cat is None:
        for key in CATEGORY_KEYS:
            if key in record:
                raw_cat = record[key]
                break
    evidence: list[str] = []
    for key in EVIDENCE_KEYS:
        if key in item:
            evidence.extend(flatten_evidence(item[key]))
    return {
        "question": question,
        "answer": answer,
        "category": normalize_category(raw_cat),
        "raw_category": raw_cat or "",
        "evidence": sorted(dict.fromkeys(evidence)),
        "source_question_id": first_str(item, ["question_id", "query_id", "id"], default=f"{conv_id}_q{idx}"),
    }


def extract_qa(record: dict[str, Any], conv_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in QA_LIST_KEYS:
        val = record.get(key)
        if isinstance(val, list):
            for idx, item in enumerate(val):
                if isinstance(item, dict):
                    row = question_answer_pair(item, record, conv_id, idx)
                    if row:
                        rows.append(row)
            if rows:
                return rows
    row = question_answer_pair(record, record, conv_id, 0)
    return [row] if row else []


def convert(raw: Any, *, id_prefix: str = "longmemeval") -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for idx, record in enumerate(iter_records(raw)):
        conv_id = first_str(record, ["sample_id", "conversation_id", "conv_id", "dialogue_id", "id", "uuid"], default=f"{id_prefix}-{idx:05d}")
        sessions = extract_sessions(record)
        qa = extract_qa(record, conv_id)
        if not sessions and not qa:
            continue
        conversation: dict[str, Any] = {
            "speaker_a": first_str(record, ["speaker_a", "user", "participant_a"], default="SpeakerA"),
            "speaker_b": first_str(record, ["speaker_b", "assistant", "participant_b"], default="SpeakerB"),
        }
        for session_idx, (date, turns) in enumerate(sessions, start=1):
            conversation[f"session_{session_idx}_date_time"] = date
            conversation[f"session_{session_idx}"] = [
                {
                    "speaker": turn.get("speaker", "Speaker"),
                    "dia_id": turn.get("dia_id") or f"D{session_idx}:{turn_idx}",
                    "text": turn.get("text", ""),
                }
                for turn_idx, turn in enumerate(turns, start=1)
                if str(turn.get("text", "")).strip()
            ]
        samples.append(
            {
                "sample_id": conv_id,
                "conversation": conversation,
                "qa": qa,
                "source_dataset": "longmemeval",
            }
        )
    return samples
