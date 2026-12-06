"""Exercise the released H-Mem controllers with a small local memory bank."""

import json
import sys

from . import METHOD
from .external_budget import rank_records, records_from_mem0_rows


MEMORIES = (
    ("Jordan plays cello in the Lakeside quartet.", 0),
    ("Jordan rehearses cello weekly with the Lakeside quartet.", 0),
    ("The Lakeside quartet confirmed Jordan's cello rehearsal.", 0),
    ("Taylor grows basil on the kitchen windowsill.", 1),
    ("Taylor watered the basil on the kitchen windowsill.", 1),
    ("The basil on Taylor's windowsill sprouted new leaves.", 1),
)


class LocalEmbedder:
    """Use one fixed vector per synthetic topic."""

    def embed_batch(self, texts, action):
        topics = dict(MEMORIES)
        return [[1.0, 0.0] if topics[text] == 0 else [0.0, 1.0] for text in texts]


class LocalMemory:
    embedding_model = LocalEmbedder()


def deny_network(event, args):
    if event.startswith("socket."):
        raise RuntimeError(f"Offline smoke test blocked network operation {event}")


def run_smoke(budget: int) -> None:
    if not 1 <= budget <= len(MEMORIES):
        raise SystemExit(f"Offline --budget must be within 1–{len(MEMORIES)}")

    sys.addaudithook(deny_network)
    rows = [
        {
            "id": f"m{index}",
            "memory": text,
            "metadata": {"session_id": "session-1", "created_at_index": index},
        }
        for index, (text, _) in enumerate(MEMORIES, start=1)
    ]
    records = records_from_mem0_rows(rows, [], conversation_id="toy")
    decisions = rank_records(METHOD, records, budget, {"memory": LocalMemory()})
    kept = [row["memory_id"] for row in decisions if row["keep"]]
    if len(kept) != budget or len(decisions) != len(records):
        raise RuntimeError("The controller produced an invalid memory budget")
    if max(row["cluster_size"] for row in decisions) <= 1:
        raise RuntimeError(
            "Clustering did not merge the synthetic topics; check scikit-learn"
        )
    if any(row["hmem_epm_negative_pressure"] != 0 for row in decisions):
        raise RuntimeError("The controller produced negative pressure")
    if not any(row["hmem_epm_positive_pressure"] > 0 for row in decisions):
        raise RuntimeError("The fixture did not exercise positive pressure")
    print(json.dumps({"method": METHOD, "budget": budget, "kept": kept}))
