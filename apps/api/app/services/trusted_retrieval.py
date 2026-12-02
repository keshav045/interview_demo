"""Versioned trusted-reference loading, hybrid retrieval, fusion, and metrics."""

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

DEFAULT_CORPUS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "knowledge_base" / "v1.yaml"
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#/_-]*", re.IGNORECASE)


@dataclass(frozen=True)
class EvidenceChunk:
    """A structure-preserving reference chunk with stable provenance."""

    chunk_id: str
    source_id: str
    section_id: str
    title: str
    heading: str
    text: str
    version: str
    source_kind: str
    role_ids: tuple[str, ...]
    topic_tags: tuple[str, ...]


@dataclass(frozen=True)
class TrustedCorpus:
    """Loaded and validated versioned reference corpus."""

    corpus_id: str
    corpus_version: str
    chunks: tuple[EvidenceChunk, ...]

    @property
    def source_ids(self) -> frozenset[str]:
        return frozenset(chunk.source_id for chunk in self.chunks)

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(chunk.chunk_id for chunk in self.chunks)


@dataclass(frozen=True)
class RetrievalHit:
    """One ranked hit from a single retrieval channel."""

    chunk: EvidenceChunk
    score: float
    rank: int
    channel: str


@dataclass(frozen=True)
class FusedHit:
    """A fused evidence hit with channel scores retained for diagnostics."""

    chunk: EvidenceChunk
    score: float
    rank: int
    lexical_score: float | None = None
    dense_score: float | None = None


@dataclass(frozen=True)
class RetrievalMetrics:
    """Standard information-retrieval metrics for one labeled query."""

    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


class DenseRetriever(Protocol):
    """Interface for local or hosted dense retrieval implementations."""

    def search(
        self, query: str, chunks: Sequence[EvidenceChunk], top_k: int
    ) -> Sequence[RetrievalHit]:
        """Return dense-ranked chunks for a query."""
        ...


class Reranker(Protocol):
    """Interface for an optional cross-encoder or provider-backed reranker."""

    def rerank(
        self, query: str, hits: Sequence[FusedHit], top_k: int
    ) -> Sequence[FusedHit]:
        """Return a reordered bounded candidate list."""
        ...


class StaticDenseRetriever:
    """Deterministic dense adapter for tests and offline integration checks."""

    def __init__(self, scores_by_chunk: Mapping[str, float]) -> None:
        self.scores_by_chunk = dict(scores_by_chunk)

    def search(
        self, query: str, chunks: Sequence[EvidenceChunk], top_k: int
    ) -> Sequence[RetrievalHit]:
        del query
        ranked = sorted(
            (
                (chunk, float(self.scores_by_chunk.get(chunk.chunk_id, 0.0)))
                for chunk in chunks
            ),
            key=lambda item: (-item[1], item[0].chunk_id),
        )
        return [
            RetrievalHit(chunk=chunk, score=score, rank=rank, channel="dense")
            for rank, (chunk, score) in enumerate(ranked[: max(0, top_k)], start=1)
            if score > 0.0
        ]


class HashingDenseRetriever:
    """Small dependency-free dense index using signed token and character n-gram hashing."""

    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 64:
            raise ValueError("Dense hashing dimensions must be at least 64")
        self.dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        clean = " ".join(tokenize(text))
        features = tokenize(clean)
        features.extend(clean[index : index + 3] for index in range(max(0, len(clean) - 2)))
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            index = number % self.dimensions
            vector[index] += -1.0 if number & 1 else 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def search(
        self, query: str, chunks: Sequence[EvidenceChunk], top_k: int
    ) -> Sequence[RetrievalHit]:
        query_vector = self._vector(query)
        scored = []
        for chunk in chunks:
            chunk_vector = self._vector(
                f"{chunk.title} {chunk.heading} {' '.join(chunk.topic_tags)} {chunk.text}"
            )
            score = sum(
                left * right
                for left, right in zip(query_vector, chunk_vector, strict=True)
            )
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            RetrievalHit(chunk=chunk, score=score, rank=rank, channel="dense")
            for rank, (chunk, score) in enumerate(scored[: max(0, top_k)], start=1)
        ]


class TechnicalOverlapReranker:
    """Rerank fused candidates by exact technical identifiers and query coverage."""

    def rerank(
        self, query: str, hits: Sequence[FusedHit], top_k: int
    ) -> Sequence[FusedHit]:
        query_tokens = set(tokenize(query))

        def score(hit: FusedHit) -> tuple[float, str]:
            candidate_tokens = set(
                tokenize(f"{hit.chunk.heading} {' '.join(hit.chunk.topic_tags)} {hit.chunk.text}")
            )
            coverage = len(query_tokens & candidate_tokens) / max(1, len(query_tokens))
            return (hit.score + 0.08 * coverage, hit.chunk.chunk_id)

        ranked = sorted(hits, key=lambda hit: (-score(hit)[0], score(hit)[1]))
        return [
            FusedHit(
                chunk=hit.chunk,
                score=score(hit)[0],
                rank=rank,
                lexical_score=hit.lexical_score,
                dense_score=hit.dense_score,
            )
            for rank, hit in enumerate(ranked[: max(0, top_k)], start=1)
        ]


def tokenize(text: str) -> list[str]:
    """Tokenize technical prose while preserving common identifier punctuation."""
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _required_text(value: object, field: str) -> str:
    clean = str(value or "").strip()
    if not clean:
        raise ValueError(f"Knowledge-base field '{field}' cannot be empty")
    return clean


def _required_string_list(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Knowledge-base field '{field}' must be a non-empty list")
    clean = tuple(str(item).strip() for item in value if str(item).strip())
    if len(clean) != len(value):
        raise ValueError(f"Knowledge-base field '{field}' contains an empty value")
    return clean


def _split_section(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]
    step = max_words - overlap_words
    return [
        " ".join(words[start : start + max_words])
        for start in range(0, len(words), step)
        if words[start : start + max_words]
    ]


def load_trusted_corpus(
    path: Path = DEFAULT_CORPUS_PATH,
    *,
    max_words: int = 450,
    overlap_words: int = 40,
) -> TrustedCorpus:
    """Load YAML references and split only within their authored section boundaries."""
    if max_words < 50:
        raise ValueError("max_words must be at least 50")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be between 0 and max_words - 1")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or str(raw.get("schema_version")) != "1":
        raise ValueError("Knowledge base must use schema_version 1")
    corpus_id = _required_text(raw.get("corpus_id"), "corpus_id")
    corpus_version = _required_text(raw.get("corpus_version"), "corpus_version")
    documents = raw.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Knowledge base must contain documents")

    chunks: list[EvidenceChunk] = []
    seen_sources: set[str] = set()
    seen_chunks: set[str] = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Every knowledge-base document must be an object")
        source_id = _required_text(document.get("source_id"), "source_id")
        if source_id in seen_sources:
            raise ValueError(f"Duplicate source_id '{source_id}'")
        seen_sources.add(source_id)
        title = _required_text(document.get("title"), "title")
        version = _required_text(document.get("version"), "version")
        source_kind = _required_text(document.get("source_kind"), "source_kind")
        role_ids = _required_string_list(document.get("role_ids"), "role_ids")
        topic_tags = _required_string_list(document.get("topic_tags"), "topic_tags")
        sections = document.get("sections")
        if not isinstance(sections, list) or not sections:
            raise ValueError(f"Source '{source_id}' must contain sections")

        seen_sections: set[str] = set()
        for section in sections:
            if not isinstance(section, dict):
                raise ValueError(f"Source '{source_id}' contains an invalid section")
            section_id = _required_text(section.get("section_id"), "section_id")
            if section_id in seen_sections:
                raise ValueError(f"Duplicate section_id '{source_id}:{section_id}'")
            seen_sections.add(section_id)
            heading = _required_text(section.get("heading"), "heading")
            section_text = _required_text(section.get("text"), "text")
            for part_number, chunk_text in enumerate(
                _split_section(section_text, max_words, overlap_words), start=1
            ):
                chunk_id = f"{source_id}:{section_id}:{part_number:03d}"
                if chunk_id in seen_chunks:
                    raise ValueError(f"Duplicate chunk_id '{chunk_id}'")
                seen_chunks.add(chunk_id)
                chunks.append(
                    EvidenceChunk(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        section_id=section_id,
                        title=title,
                        heading=heading,
                        text=chunk_text,
                        version=version,
                        source_kind=source_kind,
                        role_ids=role_ids,
                        topic_tags=topic_tags,
                    )
                )

    return TrustedCorpus(
        corpus_id=corpus_id,
        corpus_version=corpus_version,
        chunks=tuple(chunks),
    )


class BM25Index:
    """Small in-memory BM25 index optimized for the bounded trusted corpus."""

    def __init__(self, chunks: Sequence[EvidenceChunk], *, k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25Index requires at least one chunk")
        self.chunks = tuple(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self._term_counts: list[Counter[str]] = []
        self._lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for chunk in self.chunks:
            weighted_text = (
                f"{chunk.title} {chunk.heading} {chunk.heading} "
                f"{' '.join(chunk.topic_tags)} {chunk.text}"
            )
            counts = Counter(tokenize(weighted_text))
            self._term_counts.append(counts)
            length = sum(counts.values())
            self._lengths.append(length)
            document_frequency.update(counts.keys())
        self._average_length = sum(self._lengths) / len(self._lengths)
        document_count = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (document_count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_chunk_ids: frozenset[str] | None = None,
    ) -> list[RetrievalHit]:
        """Return BM25-ranked chunks, optionally restricted by an authorization/topic filter."""
        query_terms = tokenize(query)
        if not query_terms or top_k <= 0:
            return []
        scored: list[tuple[EvidenceChunk, float]] = []
        for chunk, counts, length in zip(
            self.chunks, self._term_counts, self._lengths, strict=True
        ):
            if allowed_chunk_ids is not None and chunk.chunk_id not in allowed_chunk_ids:
                continue
            score = 0.0
            length_norm = 1.0 - self.b + self.b * length / self._average_length
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                numerator = frequency * (self.k1 + 1.0)
                denominator = frequency + self.k1 * length_norm
                score += self._idf.get(term, 0.0) * numerator / denominator
            if score > 0.0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            RetrievalHit(chunk=chunk, score=score, rank=rank, channel="lexical")
            for rank, (chunk, score) in enumerate(scored[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    rrf_k: int = 60,
) -> list[FusedHit]:
    """Fuse independent rankings without requiring comparable channel score scales."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
    fused_scores: defaultdict[str, float] = defaultdict(float)
    chunks: dict[str, EvidenceChunk] = {}
    lexical_scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            chunks[chunk_id] = hit.chunk
            fused_scores[chunk_id] += 1.0 / (rrf_k + rank)
            if hit.channel == "lexical":
                lexical_scores[chunk_id] = hit.score
            elif hit.channel == "dense":
                dense_scores[chunk_id] = hit.score
    ordered_ids = sorted(fused_scores, key=lambda key: (-fused_scores[key], key))
    return [
        FusedHit(
            chunk=chunks[chunk_id],
            score=fused_scores[chunk_id],
            rank=rank,
            lexical_score=lexical_scores.get(chunk_id),
            dense_score=dense_scores.get(chunk_id),
        )
        for rank, chunk_id in enumerate(ordered_ids, start=1)
    ]


class HybridRetriever:
    """Filter, retrieve, fuse, and optionally rerank trusted evidence."""

    def __init__(
        self,
        corpus: TrustedCorpus,
        *,
        dense_retriever: DenseRetriever | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.corpus = corpus
        self.lexical_index = BM25Index(corpus.chunks)
        self.dense_retriever = dense_retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        role_id: str | None = None,
        topic_tags: Sequence[str] = (),
        candidates_per_channel: int = 20,
        top_k: int = 5,
    ) -> list[FusedHit]:
        """Return bounded evidence after role/topic filtering and reciprocal rank fusion."""
        required_topics = {tag.lower() for tag in topic_tags}
        eligible = tuple(
            chunk
            for chunk in self.corpus.chunks
            if (role_id is None or role_id in chunk.role_ids)
            and (
                not required_topics
                or required_topics.intersection(tag.lower() for tag in chunk.topic_tags)
            )
        )
        allowed_ids = frozenset(chunk.chunk_id for chunk in eligible)
        lexical = self.lexical_index.search(
            query,
            top_k=candidates_per_channel,
            allowed_chunk_ids=allowed_ids,
        )
        rankings: list[Sequence[RetrievalHit]] = [lexical]
        if self.dense_retriever is not None:
            rankings.append(
                self.dense_retriever.search(query, eligible, candidates_per_channel)
            )
        fused = reciprocal_rank_fusion(rankings)
        if self.reranker is not None:
            fused = list(self.reranker.rerank(query, fused, top_k))
        return fused[: max(0, top_k)]


def format_evidence_for_prompt(hits: Sequence[FusedHit], *, max_chars: int = 6000) -> str:
    """Serialize bounded trusted evidence with stable source and chunk identifiers."""
    blocks: list[str] = []
    consumed = 0
    for hit in hits:
        block = (
            f'<reference source_id="{hit.chunk.source_id}" '
            f'chunk_id="{hit.chunk.chunk_id}" version="{hit.chunk.version}">\n'
            f"{hit.chunk.heading}\n{hit.chunk.text}\n</reference>"
        )
        if consumed + len(block) > max_chars:
            break
        blocks.append(block)
        consumed += len(block)
    return "\n".join(blocks)


def evaluate_retrieval(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: set[str] | frozenset[str],
    *,
    k: int,
) -> RetrievalMetrics:
    """Compute Precision@K, Recall@K, reciprocal rank, and binary nDCG@K."""
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant_chunk_ids:
        raise ValueError("relevant_chunk_ids cannot be empty")
    top = list(retrieved_chunk_ids[:k])
    hits = sum(chunk_id in relevant_chunk_ids for chunk_id in top)
    precision = hits / k
    recall = hits / len(relevant_chunk_ids)
    reciprocal_rank = next(
        (1.0 / rank for rank, chunk_id in enumerate(top, start=1) if chunk_id in relevant_chunk_ids),
        0.0,
    )
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(top, start=1)
        if chunk_id in relevant_chunk_ids
    )
    ideal_hits = min(k, len(relevant_chunk_ids))
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return RetrievalMetrics(
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        ndcg_at_k=dcg / ideal_dcg if ideal_dcg else 0.0,
    )
