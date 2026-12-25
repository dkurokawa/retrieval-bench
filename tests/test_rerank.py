from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from retrieval_bench.chunking import Chunk
from retrieval_bench.retrievers import rerank
from retrieval_bench.retrievers.rerank import RerankRetriever


class FixedRankingRetriever:
    """A stub retriever that always returns a pre-set ranking."""

    def __init__(self, ranking: list[tuple[str, float]], encoder_id: str | None = None) -> None:
        self._ranking = ranking
        self.indexed_doc_ids: set[str] | None = None
        if encoder_id is not None:
            self.encoder_identifier = encoder_id

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.indexed_doc_ids = {c.doc_id for c in chunks}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self._ranking[:k]


class FakeScorer:
    """Scores passages by dict lookup on their text and records every call."""

    def __init__(self, scores: dict[str, float], bad_length: bool = False) -> None:
        self._scores = scores
        self._bad_length = bad_length
        self.calls: list[tuple[str, list[str]]] = []

    def identifier(self) -> str:
        return "fake-scorer"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        self.calls.append((query, list(passages)))
        values = [self._scores[p] for p in passages]
        if self._bad_length:
            values = values[:-1]
        return np.asarray(values, dtype=np.float64)


def chunks_for(*pairs: tuple[str, str]) -> list[Chunk]:
    counts: dict[str, int] = {}
    chunks = []
    for doc_id, text in pairs:
        index = counts.get(doc_id, 0)
        counts[doc_id] = index + 1
        chunks.append(Chunk(doc_id=doc_id, chunk_index=index, text=text))
    return chunks


def make(
    ranking: list[tuple[str, float]],
    scores: dict[str, float],
    chunks: list[Chunk],
    depth: int = 100,
) -> tuple[RerankRetriever, FakeScorer]:
    scorer = FakeScorer(scores)
    retriever = RerankRetriever(FixedRankingRetriever(ranking), depth=depth, scorer=scorer)
    retriever.index(chunks)
    return retriever, scorer


def test_reorders_base_candidates_by_scorer() -> None:
    chunks = chunks_for(("a", "ta"), ("b", "tb"), ("c", "tc"))
    retriever, _ = make(
        [("a", 3.0), ("b", 2.0), ("c", 1.0)], {"ta": 0.1, "tb": 0.5, "tc": 0.9}, chunks
    )
    assert retriever.search("q", 3) == [("c", 0.9), ("b", 0.5), ("a", 0.1)]


def test_doc_score_is_max_over_its_chunks() -> None:
    chunks = chunks_for(("a", "a0"), ("a", "a1"), ("b", "b0"))
    retriever, _ = make([("a", 2.0), ("b", 1.0)], {"a0": 0.1, "a1": 0.8, "b0": 0.5}, chunks)
    assert retriever.search("q", 2) == [("a", 0.8), ("b", 0.5)]


def test_only_top_depth_candidates_are_scored_and_returned() -> None:
    chunks = chunks_for(("a", "ta"), ("b", "tb"), ("c", "tc"))
    retriever, scorer = make(
        [("a", 3.0), ("b", 2.0), ("c", 1.0)],
        {"ta": 0.1, "tb": 0.2, "tc": 0.9},
        chunks,
        depth=2,
    )
    results = retriever.search("q", 10)
    assert [d for d, _ in results] == ["b", "a"]
    assert scorer.calls == [("q", ["ta", "tb"])]


def test_k_truncates_results() -> None:
    chunks = chunks_for(("a", "ta"), ("b", "tb"), ("c", "tc"))
    retriever, _ = make(
        [("a", 3.0), ("b", 2.0), ("c", 1.0)], {"ta": 0.1, "tb": 0.5, "tc": 0.9}, chunks
    )
    assert [d for d, _ in retriever.search("q", 2)] == ["c", "b"]


def test_ties_are_broken_by_doc_id_ascending() -> None:
    chunks = chunks_for(("b", "tb"), ("a", "ta"))
    retriever, _ = make([("b", 2.0), ("a", 1.0)], {"ta": 0.5, "tb": 0.5}, chunks)
    assert [d for d, _ in retriever.search("q", 2)] == ["a", "b"]


def test_empty_base_result_returns_empty_without_scoring() -> None:
    retriever, scorer = make([], {}, chunks_for(("a", "ta")))
    assert retriever.search("q", 5) == []
    assert scorer.calls == []


def test_scorer_called_once_per_query_with_all_candidate_chunks() -> None:
    chunks = chunks_for(("a", "a0"), ("a", "a1"), ("b", "b0"), ("z", "z0"))
    retriever, scorer = make(
        [("b", 2.0), ("a", 1.0)], {"a0": 0.1, "a1": 0.2, "b0": 0.3, "z0": 0.9}, chunks
    )
    retriever.search("q", 5)
    assert scorer.calls == [("q", ["b0", "a0", "a1"])]


def test_search_before_index_raises() -> None:
    retriever = RerankRetriever(FixedRankingRetriever([]), scorer=FakeScorer({}))
    with pytest.raises(RuntimeError, match="before index"):
        retriever.search("q", 1)


@pytest.mark.parametrize("depth", [0, -1])
def test_rejects_non_positive_depth(depth: int) -> None:
    with pytest.raises(ValueError, match="depth"):
        RerankRetriever(FixedRankingRetriever([]), depth=depth, scorer=FakeScorer({}))


def test_score_length_mismatch_raises() -> None:
    chunks = chunks_for(("a", "ta"), ("b", "tb"))
    retriever = RerankRetriever(
        FixedRankingRetriever([("a", 1.0), ("b", 0.5)]),
        scorer=FakeScorer({"ta": 1.0, "tb": 2.0}, bad_length=True),
    )
    retriever.index(chunks)
    with pytest.raises(ValueError, match="scores"):
        retriever.search("q", 2)


def test_unknown_candidate_doc_raises_key_error() -> None:
    retriever, _ = make([("ghost", 1.0)], {}, chunks_for(("a", "ta")))
    with pytest.raises(KeyError):
        retriever.search("q", 1)


def test_encoder_identifier_passthrough() -> None:
    with_encoder = RerankRetriever(
        FixedRankingRetriever([], encoder_id="enc-1"), scorer=FakeScorer({})
    )
    without = RerankRetriever(FixedRankingRetriever([]), scorer=FakeScorer({}))
    assert with_encoder.encoder_identifier == "enc-1"
    assert without.encoder_identifier is None


def test_index_forwards_chunks_to_base_and_sets_reranker_identifier() -> None:
    base = FixedRankingRetriever([])
    retriever = RerankRetriever(base, scorer=FakeScorer({}))
    assert retriever.reranker_identifier is None
    retriever.index(iter(chunks_for(("a", "ta"), ("b", "tb"))))  # type: ignore[arg-type]
    assert base.indexed_doc_ids == {"a", "b"}
    assert retriever.reranker_identifier == "fake-scorer"


def test_default_scorer_is_constructed_lazily_at_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[str] = []

    class StubCrossEncoder(FakeScorer):
        def __init__(self, model_name: str) -> None:
            super().__init__({})
            constructed.append(model_name)

    monkeypatch.setattr(rerank, "CrossEncoderScorer", StubCrossEncoder)
    retriever = RerankRetriever(FixedRankingRetriever([]), model_name="my-model")
    assert constructed == []
    retriever.index([])
    assert constructed == ["my-model"]
    assert retriever.reranker_identifier == "fake-scorer"
