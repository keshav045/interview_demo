"""Small CPU ONNX embeddings and cross-encoder adapters for trusted retrieval."""

from collections.abc import Sequence
from dataclasses import replace
from threading import RLock
from typing import Any

import numpy as np

from app.services.trusted_retrieval import EvidenceChunk, FusedHit, RetrievalHit

INFERENCE_LOCK = RLock()


class BGEDenseRetriever:
    def __init__(self, chunks: Sequence[EvidenceChunk], cache_dir: str, *, allow_download: bool = False, model: Any = None):
        if model is None:
            from fastembed import TextEmbedding
            model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=cache_dir,
                                  threads=2, providers=["CPUExecutionProvider"],
                                  local_files_only=not allow_download)
        self.model = model
        self.ids = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}
        with INFERENCE_LOCK:
            self.vectors = np.asarray(list(model.embed(
                [f"{chunk.heading}\n{chunk.text}" for chunk in chunks], batch_size=8,
            )), dtype=np.float32)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors /= np.maximum(norms, 1e-12)

    def search(self, query: str, chunks: Sequence[EvidenceChunk], top_k: int) -> Sequence[RetrievalHit]:
        with INFERENCE_LOCK:
            vector = np.asarray(list(self.model.query_embed(query))[0], dtype=np.float32)
        vector /= max(float(np.linalg.norm(vector)), 1e-12)
        ranked = sorted(((chunk, float(self.vectors[self.ids[chunk.chunk_id]] @ vector))
                         for chunk in chunks if chunk.chunk_id in self.ids),
                        key=lambda item: (-item[1], item[0].chunk_id))
        return [RetrievalHit(chunk=chunk, score=score, rank=index, channel="dense")
                for index, (chunk, score) in enumerate(ranked[:max(0, top_k)], start=1)]


class MiniLMReranker:
    def __init__(self, cache_dir: str, *, allow_download: bool = False, model: Any = None):
        if model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            model = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=cache_dir,
                                     threads=2, providers=["CPUExecutionProvider"],
                                     local_files_only=not allow_download)
        self.model = model

    def rerank(self, query: str, hits: Sequence[FusedHit], top_k: int) -> Sequence[FusedHit]:
        if not hits:
            return []
        with INFERENCE_LOCK:
            scores = list(self.model.rerank(query, [hit.chunk.text for hit in hits], batch_size=8))
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: (-float(pair[1]), pair[0].chunk.chunk_id))
        return [replace(hit, rank=index, score=float(score))
                for index, (hit, score) in enumerate(ranked[:max(0, top_k)], start=1)]
