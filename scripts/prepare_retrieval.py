"""Download and smoke-test the two small ONNX retrieval models explicitly."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from app.config import Settings  # noqa: E402
from app.services.neural_retrieval import BGEDenseRetriever, MiniLMReranker  # noqa: E402
from app.services.trusted_retrieval import HybridRetriever, load_trusted_corpus  # noqa: E402

if __name__ == "__main__":
    cfg = Settings()
    corpus = load_trusted_corpus()
    cache_dir = str(Path(cfg.storage_dir).resolve() / "retrieval_models")
    retriever = HybridRetriever(corpus,
        dense_retriever=BGEDenseRetriever(corpus.chunks, cache_dir, allow_download=True),
        reranker=MiniLMReranker(cache_dir, allow_download=True))
    hits = retriever.retrieve("How do we measure retrieval quality with recall and nDCG?", top_k=3)
    if not hits or hits[0].chunk.source_id != "ix-rag-evaluation-v1":
        raise RuntimeError("Neural retrieval smoke did not retrieve the expected reference")
    print(json.dumps({"dense": "BAAI/bge-small-en-v1.5", "reranker": "Xenova/ms-marco-MiniLM-L-6-v2",
                      "results": [hit.chunk.chunk_id for hit in hits]}))
