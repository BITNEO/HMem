from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", str(text).lower())


def approx_tokens(text: str) -> int:
    return max(1, int(len(str(text)) / 4))


@dataclass
class MemoryRecord:
    memory_id: str
    text: str
    conversation_id: str
    session_id: str
    turn_id: str
    evidence_id: str = ""
    created_at: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    active: bool = True
    deleted: bool = False
    positive_state: float = 0.0
    negative_state: float = 0.0
    lamb: float = 0.2
    utility_ema: float = 0.65
    access_count: int = 0
    hmem_score: float = 0.0
    duplicate_of: str = ""
    contradicted_by: str = ""

    def token_cost(self) -> int:
        return approx_tokens(self.text)

    def hmem_metadata(self) -> dict[str, Any]:
        data = dict(self.metadata)
        data.update(
            {
                "conversation_id": self.conversation_id,
                "session_id": self.session_id,
                "turn_id": self.turn_id,
                "evidence_id": self.evidence_id,
                "created_at_index": self.created_at,
                "hmem_active": self.active,
                "hmem_deleted": self.deleted,
                "hmem_lambda": self.lamb,
                "hmem_positive_state": self.positive_state,
                "hmem_negative_state": self.negative_state,
                "hmem_score": self.hmem_score,
                "hmem_access_count": self.access_count,
                "hmem_duplicate_of": self.duplicate_of,
                "hmem_contradicted_by": self.contradicted_by,
            }
        )
        return data
