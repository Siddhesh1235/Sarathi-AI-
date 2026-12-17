"""Knowledge Base service: document lifecycle, indexing, hybrid retrieval and export.

Document lifecycle (governance): ``draft -> approved -> archived``. Citizens are served only
``approved`` content in production; ``sample`` seed content is visible only in dev/UAT.

Retrieval: dense vectors + BM25 fused with Reciprocal Rank Fusion (RRF). Multilingual
recall is improved by indexing each chunk together with its configured Marathi/Hindi
keyword aliases, and (when an LLM is enabled) by query rewriting to English.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from sqlalchemy import select

from sarathi.core.config import PROJECT_ROOT, Settings
from sarathi.core.logging import get_logger
from sarathi.db.models import KBDocument
from sarathi.db.session import db_session
from sarathi.knowledge.bm25 import BM25Index
from sarathi.knowledge.chunking import chunk_document
from sarathi.knowledge.vector_store import VectorRecord, VectorStore
from sarathi.llm.embeddings import Embedder

log = get_logger(__name__)
SEED_DIR = PROJECT_ROOT / "data" / "knowledge_base"


@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    doc_type: str
    department: str | None
    language: str
    status: str
    url: str | None = None


class KnowledgeBaseService:
    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings):
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self.bm25 = BM25Index()
        self._payloads: dict[str, dict] = {}

    # ------------------------------------------------------------ lifecycle
    async def initialize(self, seed_dir: Path = SEED_DIR) -> None:
        with db_session() as s:
            empty = s.scalar(select(KBDocument.id).limit(1)) is None
        if empty and seed_dir.exists():
            self._seed(seed_dir)
        if not await self.store.all_payloads():
            await self.reindex_all()
        await self._refresh_keyword_index()

    def _seed(self, seed_dir: Path) -> None:
        count = 0
        with db_session() as s:
            for path in sorted(seed_dir.glob("*.yaml")):
                with open(path, encoding="utf-8") as fh:
                    docs = yaml.safe_load(fh) or []
                for d in docs:
                    s.add(KBDocument(id=d["id"], title=d["title"], doc_type=d.get("doc_type", "faq"),
                                     department=d.get("department"), language=d.get("language", "en"),
                                     content=d["content"].strip(),
                                     meta={"keywords": d.get("keywords", []), "url": d.get("url"),
                                           "source": d.get("source", "seed")},
                                     status=d.get("status", "sample")))
                    count += 1
        log.info("seeded %d knowledge base documents", count)

    async def _refresh_keyword_index(self) -> None:
        payloads = await self.store.all_payloads()
        self._payloads = {pid: p for pid, p in payloads}
        self.bm25.build([(pid, p.get("index_text", p.get("text", ""))) for pid, p in payloads])

    # ------------------------------------------------------------- indexing
    async def index_document(self, doc: KBDocument, refresh: bool = True) -> int:
        await self.store.delete_where({"doc_id": doc.id})
        if doc.status == "archived":
            if refresh:
                await self._refresh_keyword_index()
            return 0
        chunks = chunk_document(doc.id, doc.title, doc.content, {"doc_type": doc.doc_type})
        if not chunks:
            return 0
        keywords = " ".join((doc.meta or {}).get("keywords", []))
        index_texts = [f"{c.text}\n{keywords}".strip() for c in chunks]
        vectors = await self.embedder.embed(index_texts)
        records = [
            VectorRecord(c.id, vectors[i], {
                "doc_id": doc.id, "title": doc.title, "text": c.text, "index_text": index_texts[i],
                "doc_type": doc.doc_type, "department": doc.department, "language": doc.language,
                "status": doc.status, "section": c.meta.get("section"), "url": (doc.meta or {}).get("url"),
                "version": doc.version,
            })
            for i, c in enumerate(chunks)
        ]
        await self.store.upsert(records)
        if refresh:
            await self._refresh_keyword_index()
        return len(records)

    async def reindex_all(self) -> dict:
        with db_session() as s:
            docs = list(s.scalars(select(KBDocument)))
        total = 0
        for doc in docs:
            total += await self.index_document(doc, refresh=False)
        await self._refresh_keyword_index()
        log.info("re-indexed %d documents into %d chunks", len(docs), total)
        return {"documents": len(docs), "chunks": total, "embedder": self.embedder.id}

    # ------------------------------------------------------------ retrieval
    def _servable_statuses(self) -> list[str]:
        return ["approved", "sample", "draft"] if self.settings.serve_unapproved_kb else ["approved"]

    async def search(self, query: str, top_k: int | None = None, filters: dict | None = None,
                     rrf_k: int = 60) -> list[Passage]:
        top_k = top_k or self.settings.rag_top_k
        filters = {**(filters or {}), "status": self._servable_statuses()}
        vector = await self.embedder.embed_one(query)
        dense = await self.store.search(vector, top_k=top_k * 4, filters=filters)
        sparse = [(pid, sc, cov) for pid, sc, cov in self.bm25.search(query, top_k * 4)
                  if pid in self._payloads and _payload_ok(self._payloads[pid], filters)]

        fused: dict[str, float] = {}
        dense_score = {h.id: h.score for h in dense}
        # BM25 squashed to [0,1) and discounted by query-term coverage (sqrt keeps partial matches useful).
        sparse_score = {pid: sc / (sc + 6.0) * cov ** 0.5 for pid, sc, cov in sparse}
        for rank, hit in enumerate(dense):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (pid, _, _) in enumerate(sparse):
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (rrf_k + rank + 1)
        payload_of = {h.id: h.payload for h in dense} | {pid: self._payloads[pid] for pid, _, _ in sparse}

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        passages: list[Passage] = []
        seen_docs: dict[str, int] = {}
        for pid, _rrf in ranked:
            p = payload_of[pid]
            if seen_docs.get(p["doc_id"], 0) >= 2:  # diversity: max 2 chunks per document
                continue
            seen_docs[p["doc_id"]] = seen_docs.get(p["doc_id"], 0) + 1
            # Ranking uses RRF; the exposed relevance is a calibrated [0,1] similarity used for gating.
            relevance = max(dense_score.get(pid, 0.0), sparse_score.get(pid, 0.0))
            passages.append(Passage(pid, p["doc_id"], p["title"], p["text"], round(relevance, 4),
                                    p.get("doc_type", ""), p.get("department"), p.get("language", "en"),
                                    p.get("status", ""), p.get("url")))
            if len(passages) >= top_k:
                break
        return passages

    # ----------------------------------------------------- document admin
    def list_documents(self, status: str | None = None, doc_type: str | None = None) -> list[dict]:
        with db_session() as s:
            stmt = select(KBDocument).order_by(KBDocument.updated_at.desc())
            if status:
                stmt = stmt.where(KBDocument.status == status)
            if doc_type:
                stmt = stmt.where(KBDocument.doc_type == doc_type)
            return [_doc_dict(d) for d in s.scalars(stmt)]

    def get_document(self, doc_id: str) -> dict | None:
        with db_session() as s:
            doc = s.get(KBDocument, doc_id)
            return _doc_dict(doc, full=True) if doc else None

    async def upsert_document(self, data: dict, editor: str) -> dict:
        with db_session() as s:
            doc = s.get(KBDocument, data["id"]) if data.get("id") else None
            if doc is None:
                doc = KBDocument(**{k: v for k, v in data.items() if k in {"id", "title", "doc_type", "department",
                                                                          "language", "content"}})
                doc.meta = {"keywords": data.get("keywords", []), "url": data.get("url"), "created_by": editor}
                doc.status = "draft"
                s.add(doc)
            else:
                for field in ("title", "doc_type", "department", "language", "content"):
                    if field in data and data[field] is not None:
                        setattr(doc, field, data[field])
                doc.meta = {**(doc.meta or {}), "keywords": data.get("keywords", (doc.meta or {}).get("keywords", [])),
                            "url": data.get("url", (doc.meta or {}).get("url")), "updated_by": editor}
                doc.version += 1
                doc.status = "draft"  # any edit requires re-approval
            s.flush()
            snapshot = _detached(doc)
        await self.index_document(snapshot)
        return _doc_dict(snapshot, full=True)

    async def set_status(self, doc_id: str, status: str, actor: str) -> dict | None:
        with db_session() as s:
            doc = s.get(KBDocument, doc_id)
            if doc is None:
                return None
            doc.status = status
            if status == "approved":
                doc.approved_by, doc.approved_at = actor, datetime.now(timezone.utc)
            s.flush()
            snapshot = _detached(doc)
        await self.index_document(snapshot)
        return _doc_dict(snapshot, full=True)

    async def export(self) -> dict:
        """Full data handover package - PCMC owns documents, chunks and embeddings (RFP 5.4.8)."""
        return {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "embedder_id": self.embedder.id,
            "documents": [self.get_document(d["id"]) for d in self.list_documents()],
            "vectors": await self.store.export(),
        }


def _payload_ok(payload: dict, filters: dict) -> bool:
    for key, expected in filters.items():
        value = payload.get(key)
        if isinstance(expected, (list, tuple, set)) and value not in expected:
            return False
        if not isinstance(expected, (list, tuple, set)) and value != expected:
            return False
    return True


def _detached(doc: KBDocument) -> KBDocument:
    copy = KBDocument(id=doc.id, title=doc.title, doc_type=doc.doc_type, department=doc.department,
                      language=doc.language, content=doc.content, meta=dict(doc.meta or {}), status=doc.status,
                      version=doc.version, approved_by=doc.approved_by, approved_at=doc.approved_at)
    copy.updated_at = doc.updated_at
    return copy


def _doc_dict(doc: KBDocument, full: bool = False) -> dict:
    data = {"id": doc.id, "title": doc.title, "doc_type": doc.doc_type, "department": doc.department,
            "language": doc.language, "status": doc.status, "version": doc.version,
            "approved_by": doc.approved_by,
            "approved_at": doc.approved_at.isoformat() if doc.approved_at else None,
            "updated_at": doc.updated_at.isoformat() if doc.updated_at else None}
    if full:
        data["content"] = doc.content
        data["meta"] = doc.meta
    return data


def passages_to_json(passages: list[Passage]) -> str:
    return json.dumps([asdict(p) for p in passages], ensure_ascii=False)
