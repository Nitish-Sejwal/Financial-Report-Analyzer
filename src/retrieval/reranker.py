import logging
import torch
from typing import Optional, List
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH_SIZE = 64
MAX_CHARS = 500


class Reranker:
    _model_cache = {}

    def __init__(self, model_name: str = DEFAULT_MODEL):
        if model_name not in Reranker._model_cache:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading reranker {model_name} on {device}")
            Reranker._model_cache[model_name] = CrossEncoder(model_name, device=device)

        self._model = Reranker._model_cache[model_name]

        self.last_scores: dict = {}

    def rerank(
        self,
        query: str,
        chunks: List[Chunk],
        top_k: int = 5,
        min_score: Optional[float] = None,
        show_progress: bool = False
    ) -> List[Chunk]:
        if not chunks:
            self.last_scores = {}
            return []

        if not query or not query.strip():
            self.last_scores = {}
            return chunks[:top_k]

        formatted_chunks = []
        for c in chunks:
            text = self._format_chunk(c)
            if len(text) > MAX_CHARS:
                text = text[:MAX_CHARS] + "..."
            formatted_chunks.append(text)

        all_scores = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = formatted_chunks[i:i+BATCH_SIZE]
            pairs = [(query, text) for text in batch_chunks]

            try:
                scores = self._model.predict(pairs)
                all_scores.extend(scores.tolist() if hasattr(scores, 'tolist') else scores)
            except Exception as e:
                logger.warning(f"Batch reranking failed: {e}")

                self.last_scores = {}
                return chunks[:top_k]

        scored = list(zip(chunks, all_scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        if min_score is not None:
            scored = [(c, s) for c, s in scored if s >= min_score]

        result = scored[:top_k]
        self.last_scores = {c.chunk_id: float(s) for c, s in result}
        return [c for c, _ in result]

    def _format_chunk(self, chunk: Chunk) -> str:
        if chunk.chunk_type == "table":
            return f"Financial table from {chunk.doc_name}: {chunk.content}"
        return chunk.content


@lru_cache(maxsize=1)
def get_reranker(model_name: str = DEFAULT_MODEL) -> Reranker:
    return Reranker(model_name)
