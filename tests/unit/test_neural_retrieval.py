"""Verify semantic adapter ranking, filtering and reranker order without network access."""

from app.services.neural_retrieval import BGEDenseRetriever, MiniLMReranker
from app.services.trusted_retrieval import FusedHit, load_trusted_corpus


class Embeddings:
    def embed(self, documents, **kwargs):
        return [[1, 0], [0, 1]][:len(documents)]

    def query_embed(self, query):
        return [[0, 1]]


class RerankModel:
    def rerank(self, query, documents, **kwargs):
        return [0.1, 0.9]


def test_dense_adapter_respects_eligible_chunks_and_cosine_order():
    chunks = load_trusted_corpus().chunks[:2]
    dense = BGEDenseRetriever(chunks, "unused", model=Embeddings())
    hits = dense.search("semantic query", chunks, 2)
    assert hits[0].chunk == chunks[1]
    assert hits[0].score == 1
    filtered = dense.search("semantic query", chunks[:1], 2)
    assert len(filtered) == 1 and filtered[0].chunk == chunks[0]


def test_cross_encoder_preserves_provenance_and_reassigns_rank():
    chunks = load_trusted_corpus().chunks[:2]
    hits = [FusedHit(chunk=chunk, score=0.01, rank=index, dense_score=0.2)
            for index, chunk in enumerate(chunks, start=1)]
    ranked = MiniLMReranker("unused", model=RerankModel()).rerank("query", hits, 1)
    assert len(ranked) == 1 and ranked[0].chunk == chunks[1]
    assert ranked[0].rank == 1 and ranked[0].dense_score == 0.2
