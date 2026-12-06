from __future__ import annotations

import importlib
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def mem0_commit(repo_path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def mem0_package_version() -> str:
    try:
        return importlib.metadata.version("mem0ai")
    except Exception:
        return "not-installed"


def import_official_memory(repo_path: Path):
    repo_path = repo_path.resolve()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    # The evaluation creates one embedded Qdrant store per conversation. Mem0's
    # anonymous telemetry opens an additional embedded Qdrant migration store
    # keyed by a module-level mem0_dir, which can stay locked across host
    # instances. Disable telemetry for deterministic offline benchmark runs.
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    try:
        mod = importlib.import_module("mem0")
        return getattr(mod, "Memory")
    except Exception as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            f"Unable to import official Mem0 from {repo_path}. Install it with "
            "`python -m pip install -r requirements-benchmark.txt`."
        ) from exc


def _with_v1(base_url: str | None) -> str | None:
    if not base_url:
        return None
    base_url = base_url.rstrip("/")
    return base_url if base_url.endswith("/v1") else base_url + "/v1"


def build_mem0_config(
    *,
    store_dir: Path,
    collection_name: str,
    llm_provider: str,
    llm_model: str,
    llm_base_url: str | None,
    embedder_provider: str,
    embed_model: str,
    embed_base_url: str | None,
    embed_cache_dir: str | None,
    embedding_dims: int,
    version: str = "v1.1",
) -> dict[str, Any]:
    llm_config: dict[str, Any] = {"model": llm_model, "temperature": 0.0, "max_tokens": 512}
    embed_config: dict[str, Any] = {"model": embed_model, "embedding_dims": embedding_dims}
    if llm_provider == "openai" and llm_base_url:
        llm_config["openai_base_url"] = _with_v1(llm_base_url)
    if llm_provider == "lmstudio" and llm_base_url:
        llm_config["lmstudio_base_url"] = _with_v1(llm_base_url)
    if embedder_provider == "openai" and embed_base_url:
        embed_config["openai_base_url"] = _with_v1(embed_base_url)
    if embedder_provider == "lmstudio" and embed_base_url:
        embed_config["lmstudio_base_url"] = _with_v1(embed_base_url)
    if embedder_provider == "huggingface":
        model_kwargs = {}
        if embed_cache_dir:
            model_kwargs["cache_folder"] = embed_cache_dir
        embed_config["model_kwargs"] = model_kwargs

    return {
        "llm": {"provider": llm_provider, "config": llm_config},
        "embedder": {"provider": embedder_provider, "config": embed_config},
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": str(store_dir / "qdrant"),
                "collection_name": collection_name,
                "embedding_model_dims": embedding_dims,
                "on_disk": False,
            },
        },
        "history_db_path": str(store_dir / "history.db"),
        "version": version,
    }


def redacted_mem0_config(config: dict[str, Any]) -> dict[str, Any]:
    def scrub(obj):
        if isinstance(obj, dict):
            out = {}
            for key, value in obj.items():
                if "key" in key.lower() or "token" in key.lower():
                    out[key] = "[REDACTED]"
                else:
                    out[key] = scrub(value)
            return out
        if isinstance(obj, list):
            return [scrub(v) for v in obj]
        return obj

    return scrub(config)


class OfficialMem0Host:
    def __init__(
        self,
        *,
        repo_path: Path,
        store_dir: Path,
        collection_name: str,
        user_id: str,
        llm_provider: str,
        llm_model: str,
        llm_base_url: str | None,
        embedder_provider: str,
        embed_model: str,
        embed_base_url: str | None,
        embed_cache_dir: str | None,
        embedding_dims: int,
    ):
        self.repo_path = repo_path
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MEM0_DIR"] = str(self.store_dir / "mem0_home")
        Memory = import_official_memory(repo_path)
        self.config = build_mem0_config(
            store_dir=store_dir,
            collection_name=collection_name,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            embedder_provider=embedder_provider,
            embed_model=embed_model,
            embed_base_url=embed_base_url,
            embed_cache_dir=embed_cache_dir,
            embedding_dims=embedding_dims,
        )
        self.memory = Memory.from_config(self.config)
        self.user_id = user_id

    @property
    def filters(self) -> dict[str, Any]:
        return {"user_id": self.user_id}

    def add(self, text: str, metadata: dict[str, Any], *, infer: bool = False) -> tuple[list[dict[str, Any]], float]:
        from .controllers import now_ms

        t0 = now_ms()
        result = self.memory.add(
            [{"role": "user", "content": text}],
            user_id=self.user_id,
            metadata=metadata,
            infer=infer,
        )
        return list(result.get("results", [])), now_ms() - t0

    def search(self, query: str, *, top_k: int, threshold: float = 0.0) -> tuple[list[dict[str, Any]], float]:
        from .controllers import now_ms

        t0 = now_ms()
        result = self.memory.search(query, top_k=top_k, filters=self.filters, threshold=threshold, rerank=False)
        rows = []
        for item in result.get("results", []):
            meta = item.get("metadata") or {}
            rows.append(
                {
                    "memory_id": str(item.get("id", "")),
                    "memory_text": item.get("memory", ""),
                    "score": float(item.get("score", 0.0) or 0.0),
                    "metadata": meta,
                    "raw": item,
                }
            )
        return rows, now_ms() - t0

    def update(self, memory_id: str, text: str, metadata: dict[str, Any]) -> float:
        from .controllers import now_ms

        t0 = now_ms()
        self.memory.update(memory_id=memory_id, data=text, metadata=metadata)
        return now_ms() - t0

    def delete(self, memory_id: str) -> float:
        from .controllers import now_ms

        t0 = now_ms()
        self.memory.delete(memory_id=memory_id)
        return now_ms() - t0

    def get_all(self, *, top_k: int = 10000) -> list[dict[str, Any]]:
        return list(self.memory.get_all(filters=self.filters, top_k=top_k).get("results", []))

    def close(self) -> None:
        stores = [
            getattr(self.memory, "vector_store", None),
            getattr(self.memory, "_telemetry_vector_store", None),
            getattr(self.memory, "_entity_store", None),
        ]
        for store in stores:
            client = getattr(store, "client", None)
            close = getattr(client, "close", None)
            if callable(close):
                close()
