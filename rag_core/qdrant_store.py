"""
Qdrant-backed dense vector store for policy RAG.

Dense search + payload pre-filters live here. Keyword (BM25) stays local in HybridRetriever.
Collection name embeds the embedder fingerprint so model/dim swaps never mix vectors.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Optional

import numpy as np

from .documents import Chunk
from .vectorstore import matches

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm
except ImportError as exc:  # pragma: no cover
    raise ImportError("qdrant-client is required. pip install qdrant-client") from exc


def _point_id(chunk_id: str) -> str:
    """Stable UUID string derived from chunk_id (Qdrant accepts UUID or unsigned int)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _sanitize_collection_part(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_").lower() or "unknown"


def where_to_filter(where: dict[str, Any] | None) -> Optional[qm.Filter]:
    """Map the in-memory filter DSL to a Qdrant Filter (pre-filter)."""
    if not where:
        return None
    must: list[qm.Condition] = []
    must_not: list[qm.Condition] = []
    for key, cond in where.items():
        # Payload stores metadata fields at the top level (see _payload).
        if isinstance(cond, dict):
            for op, arg in cond.items():
                if op == "$ne":
                    must_not.append(qm.FieldCondition(key=key, match=qm.MatchValue(value=arg)))
                elif op == "$in":
                    must.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(arg))))
                elif op == "$nin":
                    must_not.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(arg))))
                elif op == "$any":
                    must.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(arg))))
                elif op in {"$gt", "$gte", "$lt", "$lte"}:
                    range_kwargs = {}
                    if op == "$gt":
                        range_kwargs["gt"] = arg
                    elif op == "$gte":
                        range_kwargs["gte"] = arg
                    elif op == "$lt":
                        range_kwargs["lt"] = arg
                    elif op == "$lte":
                        range_kwargs["lte"] = arg
                    must.append(qm.FieldCondition(key=key, range=qm.Range(**range_kwargs)))
                else:
                    raise ValueError(f"unsupported filter op {op!r} on {key}")
        else:
            must.append(qm.FieldCondition(key=key, match=qm.MatchValue(value=cond)))
    if not must and not must_not:
        return None
    return qm.Filter(must=must or None, must_not=must_not or None)


def _payload(chunk: Chunk, fingerprint: str) -> dict[str, Any]:
    meta = dict(chunk.metadata or {})
    # Flatten metadata for Qdrant field filters; keep originals too.
    out: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "fingerprint": fingerprint,
        "metadata": meta,
    }
    for k, v in meta.items():
        if k in out:
            continue
        out[k] = v
    return out


def _chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = {
            k: v
            for k, v in payload.items()
            if k not in ("chunk_id", "doc_id", "text", "fingerprint", "metadata")
        }
    return Chunk(
        chunk_id=str(payload.get("chunk_id") or ""),
        doc_id=str(payload.get("doc_id") or ""),
        text=str(payload.get("text") or ""),
        metadata=meta,
    )


class QdrantVectorStore:
    def __init__(
        self,
        dim: int,
        embedder_fingerprint: str = "unknown",
        *,
        url: str | None = None,
        api_key: str | None = None,
        collection_prefix: str | None = None,
        client: QdrantClient | None = None,
    ):
        self.dim = dim
        self.fingerprint = embedder_fingerprint
        self.chunks: list[Chunk] = []

        if client is not None:
            self.client = client
        else:
            from assessor.config import SETTINGS

            q_url = (url if url is not None else SETTINGS.qdrant_url).strip()
            q_key = (api_key if api_key is not None else SETTINGS.qdrant_api_key).strip()
            if not q_url:
                raise RuntimeError(
                    "QDRANT_URL is required (Qdrant Cloud URL, http://localhost:6333, "
                    "path:./data/qdrant, or :memory:)."
                )
            # Always the Qdrant client — Cloud / HTTP / embedded local / in-process memory.
            if q_url in {":memory:", "memory"}:
                self.client = QdrantClient(":memory:")
            elif q_url.startswith("path:"):
                self.client = QdrantClient(path=q_url[5:].strip() or "./data/qdrant")
            else:
                kwargs: dict[str, Any] = {"url": q_url}
                if q_key:
                    kwargs["api_key"] = q_key
                self.client = QdrantClient(**kwargs)

        prefix = collection_prefix
        if prefix is None:
            try:
                from assessor.config import SETTINGS

                prefix = SETTINGS.qdrant_collection_prefix
            except Exception:  # noqa: BLE001
                prefix = "vra_policy"
        fp = _sanitize_collection_part(embedder_fingerprint)
        self.collection = f"{_sanitize_collection_part(prefix)}_{fp}"[:255]
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        exists = self.client.collection_exists(self.collection)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )
        else:
            info = self.client.get_collection(self.collection)
            # vectors can be VectorParams or a dict of named vectors
            params = info.config.params.vectors
            size = getattr(params, "size", None)
            if size is not None and int(size) != self.dim:
                raise RuntimeError(
                    f"Qdrant collection {self.collection!r} has dim={size}, expected {self.dim}. "
                    "Use a different embedder fingerprint / collection prefix."
                )
        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        """Qdrant Cloud requires payload indexes for filtered queries."""
        schemas: list[tuple[str, qm.PayloadSchemaType]] = [
            ("access", qm.PayloadSchemaType.KEYWORD),  # list of group names
            ("status", qm.PayloadSchemaType.KEYWORD),
            ("trust", qm.PayloadSchemaType.KEYWORD),
            ("injection_flag", qm.PayloadSchemaType.BOOL),
            ("doc_id", qm.PayloadSchemaType.KEYWORD),
            ("clause_id", qm.PayloadSchemaType.KEYWORD),
        ]
        for field_name, schema in schemas:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=schema,
                    wait=True,
                )
            except Exception as exc:  # noqa: BLE001
                msg = str(exc).lower()
                if any(s in msg for s in ("already", "exists", "duplicate", "conflict")):
                    continue
                if "not supported" in msg:
                    continue
                if "400" in msg or "bad request" in msg:
                    continue
                raise

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(chunks):
            raise ValueError(f"vectors shape {arr.shape} does not match {len(chunks)} chunks")
        if arr.shape[1] != self.dim:
            raise ValueError(f"vector dim {arr.shape[1]} != store dim {self.dim}")

        points = [
            qm.PointStruct(
                id=_point_id(c.chunk_id),
                vector=arr[i].tolist(),
                payload=_payload(c, self.fingerprint),
            )
            for i, c in enumerate(chunks)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

        existing = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        for c in chunks:
            if c.chunk_id in existing:
                self.chunks[existing[c.chunk_id]] = c
            else:
                existing[c.chunk_id] = len(self.chunks)
                self.chunks.append(c)

    def delete_document(self, doc_id: str) -> int:
        before = len(self.chunks)
        to_remove = [c for c in self.chunks if c.doc_id == doc_id]
        if to_remove:
            self.client.delete(
                collection_name=self.collection,
                points_selector=qm.PointIdsList(points=[_point_id(c.chunk_id) for c in to_remove]),
                wait=True,
            )
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        return before - len(self.chunks)

    def allowed_indices(self, where: dict | None) -> np.ndarray:
        return np.array([i for i, c in enumerate(self.chunks) if matches(c.metadata, where)], dtype=int)

    def search(
        self, query_vector: np.ndarray, k: int = 5, where: dict | None = None
    ) -> list[tuple[Chunk, float]]:
        qv = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if qv.shape[0] != self.dim:
            raise ValueError(f"query dim {qv.shape[0]} != store dim {self.dim}")
        q_filter = where_to_filter(where)
        # Prefer query_points (qdrant-client >= 1.12); fall back to search.
        try:
            result = self.client.query_points(
                collection_name=self.collection,
                query=qv.tolist(),
                query_filter=q_filter,
                limit=max(1, k),
                with_payload=True,
            )
            points = result.points
        except AttributeError:
            points = self.client.search(
                collection_name=self.collection,
                query_vector=qv.tolist(),
                query_filter=q_filter,
                limit=max(1, k),
                with_payload=True,
            )
        out: list[tuple[Chunk, float]] = []
        for p in points:
            payload = p.payload or {}
            chunk = _chunk_from_payload(payload)
            score = float(p.score or 0.0)
            out.append((chunk, score))
        return out
