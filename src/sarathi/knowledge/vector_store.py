"""Vector database adapters (RFP 5.4.2 A).

* ``LocalVectorStore`` - persistent NumPy store on PCMC disk (dev/UAT/small deployments).
* ``QdrantVectorStore`` - self-hosted Qdrant in the PCMC Data Centre (production).

Both are owned and hosted by PCMC; embeddings are exportable at any time (RFP 5.4.8).
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from sarathi.core.config import QdrantSettings


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    payload: dict


@dataclass
class VectorHit:
    id: str
    score: float
    payload: dict


def _matches(payload: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        value = payload.get(key)
        if isinstance(expected, (list, tuple, set)):
            if value not in expected:
                return False
        elif value != expected:
            return False
    return True


class VectorStore(ABC):
    @abstractmethod
    async def upsert(self, records: list[VectorRecord]) -> None: ...

    @abstractmethod
    async def delete_where(self, filters: dict) -> None: ...

    @abstractmethod
    async def search(self, vector: np.ndarray, top_k: int, filters: dict | None = None) -> list[VectorHit]: ...

    @abstractmethod
    async def all_payloads(self) -> list[tuple[str, dict]]: ...

    @abstractmethod
    async def export(self) -> list[dict]: ...


class LocalVectorStore(VectorStore):
    def __init__(self, directory: Path, embedder_id: str):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.embedder_id = embedder_id
        self.ids: list[str] = []
        self.payloads: list[dict] = []
        self.matrix: np.ndarray | None = None
        self._load()

    @property
    def _meta_path(self) -> Path:
        return self.directory / "index.json"

    @property
    def _vec_path(self) -> Path:
        return self.directory / "vectors.npy"

    def _load(self) -> None:
        if not self._meta_path.exists():
            return
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        if meta.get("embedder_id") != self.embedder_id:
            return  # embedding model changed -> start empty, caller re-indexes
        self.ids = meta["ids"]
        self.payloads = meta["payloads"]
        self.matrix = np.load(self._vec_path) if self._vec_path.exists() else None

    def _save(self) -> None:
        self._meta_path.write_text(json.dumps({"embedder_id": self.embedder_id, "ids": self.ids,
                                               "payloads": self.payloads}, ensure_ascii=False), encoding="utf-8")
        if self.matrix is not None:
            np.save(self._vec_path, self.matrix)

    async def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        index = {rid: i for i, rid in enumerate(self.ids)}
        new_vectors = []
        for rec in records:
            if rec.id in index:
                self.payloads[index[rec.id]] = rec.payload
                self.matrix[index[rec.id]] = rec.vector
            else:
                self.ids.append(rec.id)
                self.payloads.append(rec.payload)
                new_vectors.append(rec.vector)
        if new_vectors:
            stacked = np.vstack(new_vectors).astype(np.float32)
            self.matrix = stacked if self.matrix is None else np.vstack([self.matrix, stacked])
        self._save()

    async def delete_where(self, filters: dict) -> None:
        keep = [i for i, p in enumerate(self.payloads) if not _matches(p, filters)]
        self.ids = [self.ids[i] for i in keep]
        self.payloads = [self.payloads[i] for i in keep]
        self.matrix = self.matrix[keep] if self.matrix is not None and keep else None
        self._save()

    async def search(self, vector, top_k, filters=None):
        if self.matrix is None or not self.ids:
            return []
        sims = self.matrix @ vector.astype(np.float32)
        order = np.argsort(-sims)
        hits: list[VectorHit] = []
        for i in order:
            if _matches(self.payloads[i], filters):
                hits.append(VectorHit(self.ids[i], float(sims[i]), self.payloads[i]))
                if len(hits) >= top_k:
                    break
        return hits

    async def all_payloads(self):
        return list(zip(self.ids, self.payloads, strict=True))

    async def export(self):
        if self.matrix is None:
            return []
        return [{"id": i, "payload": p, "vector": self.matrix[n].tolist()}
                for n, (i, p) in enumerate(zip(self.ids, self.payloads, strict=True))]


class QdrantVectorStore(VectorStore):
    """Qdrant REST adapter (no extra SDK dependency)."""

    def __init__(self, settings: QdrantSettings, dim: int = 0, embedder=None):
        self.s = settings
        self.dim = dim
        self.embedder = embedder  # used to probe the vector size when dim is unknown
        self._ready = False
        headers = {"api-key": settings.api_key} if settings.api_key else {}
        self.client = httpx.AsyncClient(base_url=settings.url.rstrip("/"), headers=headers, timeout=20)

    @staticmethod
    def _pid(record_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sarathi:{record_id}"))

    @staticmethod
    def _filter(filters: dict | None) -> dict | None:
        if not filters:
            return None
        must = []
        for key, value in filters.items():
            if isinstance(value, (list, tuple, set)):
                must.append({"key": key, "match": {"any": list(value)}})
            else:
                must.append({"key": key, "match": {"value": value}})
        return {"must": must}

    async def _ensure(self) -> None:
        if self._ready:
            return
        if not self.dim and self.embedder is not None:
            self.dim = int((await self.embedder.embed_one("dimension probe")).shape[0])
        resp = await self.client.get(f"/collections/{self.s.collection}")
        if resp.status_code == 404:
            create = await self.client.put(f"/collections/{self.s.collection}",
                                           json={"vectors": {"size": self.dim, "distance": "Cosine"}})
            create.raise_for_status()
        else:
            resp.raise_for_status()
        self._ready = True

    async def upsert(self, records):
        await self._ensure()
        points = [{"id": self._pid(r.id), "vector": r.vector.tolist(), "payload": {**r.payload, "_rid": r.id}}
                  for r in records]
        for i in range(0, len(points), 256):
            resp = await self.client.put(f"/collections/{self.s.collection}/points?wait=true",
                                         json={"points": points[i : i + 256]})
            resp.raise_for_status()

    async def delete_where(self, filters):
        await self._ensure()
        resp = await self.client.post(f"/collections/{self.s.collection}/points/delete?wait=true",
                                      json={"filter": self._filter(filters)})
        resp.raise_for_status()

    async def search(self, vector, top_k, filters=None):
        await self._ensure()
        body = {"vector": vector.tolist(), "limit": top_k, "with_payload": True}
        if f := self._filter(filters):
            body["filter"] = f
        resp = await self.client.post(f"/collections/{self.s.collection}/points/search", json=body)
        resp.raise_for_status()
        return [VectorHit(h["payload"].get("_rid", str(h["id"])), float(h["score"]), h["payload"])
                for h in resp.json().get("result", [])]

    async def _scroll(self, with_vectors: bool) -> list[dict]:
        await self._ensure()
        out, offset = [], None
        while True:
            body = {"limit": 512, "with_payload": True, "with_vector": with_vectors}
            if offset is not None:
                body["offset"] = offset
            resp = await self.client.post(f"/collections/{self.s.collection}/points/scroll", json=body)
            resp.raise_for_status()
            result = resp.json()["result"]
            out.extend(result["points"])
            offset = result.get("next_page_offset")
            if offset is None:
                return out

    async def all_payloads(self):
        return [(p["payload"].get("_rid", str(p["id"])), p["payload"]) for p in await self._scroll(False)]

    async def export(self):
        return [{"id": p["payload"].get("_rid"), "payload": p["payload"], "vector": p.get("vector")}
                for p in await self._scroll(True)]
