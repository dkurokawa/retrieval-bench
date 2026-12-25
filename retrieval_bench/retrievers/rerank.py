"""Cross-encoder reranking of a base retriever's top candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from retrieval_bench.chunking import Chunk
from retrieval_bench.retrievers.base import Retriever, aggregate_max_by_doc

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class PairScorer(Protocol):
    """Scores (query, passage) pairs. Implemented by CrossEncoderScorer, and by
    fakes in tests."""

    def identifier(self) -> str:
        """A stable string identifying this scorer, recorded with each run."""
        ...

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Return a 1-D array with one float per passage, in the same order."""
        ...


class CrossEncoderScorer:
    """Pair scorer backed by the optional `sentence-transformers` package."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:  # pragma: no cover
        try:
            import sentence_transformers as st_module
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for the default cross-encoder; "
                "install it with `uv sync --extra dense`"
            ) from exc
        self._model = CrossEncoder(model_name)
        device = getattr(self._model, "device", "unknown")
        # Best-effort: transformers records the resolved Hub commit on the config.
        # Without it the identifier cannot tell two versions of the same model
        # name apart, so "unknown" is recorded rather than omitting the field.
        config = getattr(getattr(self._model, "model", None), "config", None)
        revision = getattr(config, "_commit_hash", None) or "unknown"
        self._identifier = (
            f"cross-encoder:{model_name}:st={st_module.__version__}"
            f":revision={revision}:device={device}"
        )

    def identifier(self) -> str:  # pragma: no cover
        return self._identifier

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:  # pragma: no cover
        # Thin adapter over an optional, heavy ML dependency; exercised only in
        # manual runs, not in CI.
        if not passages:
            return np.zeros(0)
        scores = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        return np.asarray(scores, dtype=np.float64).reshape(-1)


class RerankRetriever:
    """Reranks a base retriever's top-``depth`` documents with a cross-encoder.

    For each query the base retriever supplies its top ``depth`` documents;
    every chunk of those documents is scored against the query in a single
    scorer call, and a document's score is the max over its chunks. Only the
    base's top-``depth`` candidates are ever returned: nothing is appended
    past ``depth``, so recall@N for N >= ``depth`` equals the base retriever's
    recall@``depth``.
    """

    def __init__(
        self,
        base: Retriever,
        model_name: str = DEFAULT_RERANK_MODEL,
        depth: int = 100,
        scorer: PairScorer | None = None,
    ) -> None:
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        self.base = base
        self.model_name = model_name
        self.depth = depth
        self._scorer = scorer
        self._chunks_by_doc: dict[str, list[Chunk]] = {}
        self._indexed = False
        self.reranker_identifier: str | None = None

    @property
    def encoder_identifier(self) -> str | None:
        """Passthrough to the base retriever's encoder identifier, if any."""
        return getattr(self.base, "encoder_identifier", None)

    def _get_scorer(self) -> PairScorer:
        if self._scorer is None:
            self._scorer = CrossEncoderScorer(self.model_name)
        return self._scorer

    def index(self, chunks: Sequence[Chunk]) -> None:
        chunk_list = list(chunks)
        by_doc: dict[str, list[Chunk]] = {}
        for c in chunk_list:
            by_doc.setdefault(c.doc_id, []).append(c)
        self._chunks_by_doc = by_doc
        self.base.index(chunk_list)
        scorer = self._get_scorer()
        self.reranker_identifier = scorer.identifier()
        self._indexed = True

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._indexed:
            raise RuntimeError("RerankRetriever.search called before index()")
        candidates = self.base.search(query, self.depth)
        if not candidates:
            return []
        chunks: list[Chunk] = []
        for doc_id, _ in candidates:
            chunks.extend(self._chunks_by_doc[doc_id])
        scores = self._get_scorer().score(query, [c.text for c in chunks])
        score_list = [float(s) for s in np.asarray(scores).tolist()]
        if len(score_list) != len(chunks):
            raise ValueError(f"scorer returned {len(score_list)} scores for {len(chunks)} passages")
        ranked = aggregate_max_by_doc(list(zip(chunks, score_list, strict=True)))
        return ranked[:k]
