"""Trusted-reference corpus, hybrid retrieval, fusion, and metric tests."""

from pathlib import Path

import pytest

from app.services.trusted_retrieval import (
    BM25Index,
    FusedHit,
    HashingDenseRetriever,
    HybridRetriever,
    StaticDenseRetriever,
    TechnicalOverlapReranker,
    evaluate_retrieval,
    format_evidence_for_prompt,
    load_trusted_corpus,
    reciprocal_rank_fusion,
)


def test_default_corpus_has_stable_unique_provenance_and_role_coverage() -> None:
    corpus = load_trusted_corpus()
    assert corpus.corpus_version == "2026.12.1"
    assert len(corpus.source_ids) == 6
    assert len(corpus.chunk_ids) == len(corpus.chunks) >= 13
    assert all(chunk.chunk_id.startswith(f"{chunk.source_id}:") for chunk in corpus.chunks)
    assert {role for chunk in corpus.chunks for role in chunk.role_ids} == {
        "backend_engineer",
        "genai_engineer",
    }


def test_loader_splits_inside_section_and_rejects_duplicate_sources(tmp_path: Path) -> None:
    repeated = " ".join(f"word{index}" for index in range(130))
    path = tmp_path / "kb.yaml"
    path.write_text(
        "\n".join(
            [
                'schema_version: "1"',
                "corpus_id: test",
                'corpus_version: "1"',
                "documents:",
                "  - source_id: stable-source",
                "    title: Test",
                '    version: "1"',
                "    source_kind: test",
                "    role_ids: [backend_engineer]",
                "    topic_tags: [testing]",
                "    sections:",
                "      - section_id: one",
                "        heading: One",
                f"        text: '{repeated}'",
            ]
        ),
        encoding="utf-8",
    )
    corpus = load_trusted_corpus(path, max_words=60, overlap_words=10)
    assert [chunk.chunk_id for chunk in corpus.chunks] == [
        "stable-source:one:001",
        "stable-source:one:002",
        "stable-source:one:003",
    ]

    duplicate = path.read_text(encoding="utf-8") + "\n" + path.read_text(encoding="utf-8").split(
        "documents:\n", maxsplit=1
    )[1]
    path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate source_id"):
        load_trusted_corpus(path, max_words=60, overlap_words=10)


def test_bm25_finds_exact_technical_terms_and_applies_role_filter() -> None:
    corpus = load_trusted_corpus()
    index = BM25Index(corpus.chunks)
    hnsw_hits = index.search("HNSW vector search retrieval recall at K", top_k=3)
    assert hnsw_hits
    assert hnsw_hits[0].chunk.source_id == "ix-rag-evaluation-v1"

    backend_ids = frozenset(
        chunk.chunk_id for chunk in corpus.chunks if "backend_engineer" in chunk.role_ids
    )
    filtered = index.search(
        "transactions migration execution plan", top_k=5, allowed_chunk_ids=backend_ids
    )
    assert filtered[0].chunk.source_id == "ix-database-systems-v1"
    assert all("backend_engineer" in hit.chunk.role_ids for hit in filtered)


def test_hybrid_rrf_combines_dense_and_lexical_rankings_deterministically() -> None:
    corpus = load_trusted_corpus()
    lexical = BM25Index(corpus.chunks).search("idempotency retry quota", top_k=4)
    preferred = next(
        chunk
        for chunk in corpus.chunks
        if chunk.chunk_id == "ix-api-reliability-v1:idempotency-and-limits:001"
    )
    dense = StaticDenseRetriever({preferred.chunk_id: 0.98})
    dense_hits = dense.search("paraphrase", corpus.chunks, 4)
    fused = reciprocal_rank_fusion([lexical, dense_hits])
    assert fused[0].chunk.chunk_id == preferred.chunk_id
    assert fused[0].lexical_score is not None
    assert fused[0].dense_score == 0.98
    assert [hit.rank for hit in fused] == list(range(1, len(fused) + 1))


def test_runtime_dense_and_reranker_return_stable_bounded_hits() -> None:
    corpus = load_trusted_corpus()
    retriever = HybridRetriever(
        corpus,
        dense_retriever=HashingDenseRetriever(dimensions=128),
        reranker=TechnicalOverlapReranker(),
    )
    first = retriever.retrieve("hybrid BM25 dense retrieval rank fusion", top_k=4)
    second = retriever.retrieve("hybrid BM25 dense retrieval rank fusion", top_k=4)
    assert 1 <= len(first) <= 4
    assert [hit.chunk.chunk_id for hit in first] == [hit.chunk.chunk_id for hit in second]
    assert any(hit.dense_score is not None for hit in first)
    assert [hit.rank for hit in first] == list(range(1, len(first) + 1))


def test_hybrid_retriever_filters_topics_formats_bounded_evidence_and_reranks() -> None:
    corpus = load_trusted_corpus()
    target = next(
        chunk
        for chunk in corpus.chunks
        if chunk.chunk_id == "ix-concurrency-distributed-v1:retries-and-circuits:001"
    )

    class ReverseReranker:
        def rerank(self, query: str, hits: list[FusedHit], top_k: int) -> list[FusedHit]:
            del query
            return list(reversed(hits))[:top_k]

    retriever = HybridRetriever(
        corpus,
        dense_retriever=StaticDenseRetriever({target.chunk_id: 0.99}),
        reranker=ReverseReranker(),
    )
    hits = retriever.retrieve(
        "dependency temporarily fails",
        role_id="backend_engineer",
        topic_tags=["retries"],
        top_k=3,
    )
    assert hits
    assert all("retries" in hit.chunk.topic_tags for hit in hits)
    prompt = format_evidence_for_prompt(hits, max_chars=2000)
    assert 'source_id="ix-concurrency-distributed-v1"' in prompt
    assert "<reference" in prompt and "</reference>" in prompt
    assert format_evidence_for_prompt(hits, max_chars=10) == ""


def test_retrieval_metrics_match_known_ranking() -> None:
    metrics = evaluate_retrieval(
        ["irrelevant", "relevant-a", "relevant-b", "other"],
        {"relevant-a", "relevant-b", "relevant-c"},
        k=3,
    )
    assert metrics.precision_at_k == pytest.approx(2 / 3)
    assert metrics.recall_at_k == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank == pytest.approx(0.5)
    assert 0.0 < metrics.ndcg_at_k < 1.0

    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_retrieval(["x"], set(), k=1)
