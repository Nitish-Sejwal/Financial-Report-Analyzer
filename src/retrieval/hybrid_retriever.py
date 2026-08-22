
import logging
import re
from dataclasses import dataclass
from typing import Optional, List, Tuple

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievalScore:
    dense_rank: Optional[int] = None      # 0-based rank in the dense (ChromaDB) results, or None if not retrieved by dense search
    keyword_rank: Optional[int] = None    # 0-based rank in the BM25 results, or None if not retrieved by keyword search
    fused_score: float = 0.0              # Reciprocal Rank Fusion score combining both


class HybridRetriever:
    """Dense + keyword hybrid search with RRF fusion."""

    def __init__(
        self,
        collection_name: str = "financial_docs",
        persist_dir: str = "./data/chroma_store",
        embed_fn=None,
        dense_multiplier: int = 3,
        rrf_k: int = 60,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Args:
            dense_multiplier: How many candidates to fetch from each source before fusion
            rrf_k: RRF smoothing parameter (higher = less penalty for lower ranks)
        """
        self.client = chromadb.PersistentClient(path=persist_dir)

        if embed_fn is None:
            embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model_name
            )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embed_fn,
        )

        self.dense_multiplier = dense_multiplier
        self.rrf_k = rrf_k

        # BM25 cache - only store IDs and text, not full Chunk objects
        self._bm25_chunk_ids: List[str] = []
        self._bm25_texts: List[str] = []
        self._bm25: Optional[BM25Okapi] = None

        # Metadata cache for quick filtering
        self._doc_names: dict[str, str] = {}  # chunk_id -> doc_name

        # Scoring breakdown from the most recent search() call, keyed by
        # chunk_id. Instance-level and overwritten on every search() --
        # fine for this app's single-user-per-session Streamlit usage, but
        # read it immediately after the search it belongs to, not later.
        self.last_scores: dict = {}

    def index_chunks(self, chunks: List[Chunk], rebuild_bm25: bool = True):
        """Index chunks in ChromaDB and optionally rebuild BM25."""
        if not chunks:
            logger.warning("No chunks to index")
            return

        logger.info(f"Indexing {len(chunks)} chunks")

        # Add to ChromaDB
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "doc_name": c.doc_name,
                    "page_number": c.page_number,
                    "chunk_type": c.chunk_type
                }
                for c in chunks
            ],
        )

        # Update BM25 cache
        for c in chunks:
            self._bm25_chunk_ids.append(c.chunk_id)
            self._bm25_texts.append(c.content)
            self._doc_names[c.chunk_id] = c.doc_name

        if rebuild_bm25:
            self._rebuild_bm25()

    def _rebuild_bm25(self):
        """Build BM25 index from cached texts."""
        if not self._bm25_texts:
            self._bm25 = None
            return

        tokenized = [self._tokenize(text) for text in self._bm25_texts]
        self._bm25 = BM25Okapi(tokenized)
        logger.debug(f"BM25 rebuilt with {len(self._bm25_texts)} chunks")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text for BM25, keeping financial symbols."""
        # Keep $, %, and decimal points
        text = re.sub(r'([$%])', r' \1 ', text)
        tokens = re.findall(r"[a-z0-9$%]+(?:\.[0-9]+)?", text.lower())
        return tokens

    def search(
        self,
        query: str,
        top_k: int = 8,
        doc_filter: Optional[str] = None
    ) -> List[Chunk]:

        if not query or not query.strip():
            self.last_scores = {}
            return []

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        candidate_k = top_k * self.dense_multiplier

        dense_ids = self._dense_search(query, candidate_k, doc_filter)
        keyword_ids = self._keyword_search(query, candidate_k, doc_filter)

        fused, fused_scores = self._fuse_results(dense_ids, keyword_ids)
        top_ids = fused[:top_k]

        dense_rank = {cid: i for i, cid in enumerate(dense_ids)}
        keyword_rank = {cid: i for i, cid in enumerate(keyword_ids)}

        self.last_scores = {
            cid: RetrievalScore(
                dense_rank=dense_rank.get(cid),
                keyword_rank=keyword_rank.get(cid),
                fused_score=fused_scores.get(cid, 0.0),
            )
            for cid in top_ids
        }

        return self._fetch_chunks_by_ids(top_ids)

    def _dense_search(self, query: str, top_k: int, doc_filter: Optional[str]) -> List[str]:
        """Search using ChromaDB."""
        where = {"doc_name": doc_filter} if doc_filter else None
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where
            )
            return results["ids"][0] if results["ids"] else []
        except Exception as e:
            logger.error(f"Dense search failed: {e}")
            return []

    def _keyword_search(self, query: str, top_k: int, doc_filter: Optional[str]) -> List[str]:
        """Search using BM25."""
        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(self._tokenize(query))
        scored = list(zip(self._bm25_chunk_ids, scores))

        if doc_filter:
            scored = [
                (cid, s) for cid, s in scored
                if self._doc_names.get(cid) == doc_filter
            ]

        scored.sort(key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in scored[:top_k]]

    def _fuse_results(self, dense_ids: List[str], keyword_ids: List[str]) -> Tuple[List[str], dict]:
        """Fuse two ranked lists using Reciprocal Rank Fusion. Returns (ranked ids, raw fused score per id)."""
        scores = {}

        for rank, cid in enumerate(dense_ids):
            scores[cid] = scores.get(cid, 0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, cid in enumerate(keyword_ids):
            scores[cid] = scores.get(cid, 0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
        return ranked, scores

    def _fetch_chunks_by_ids(self, chunk_ids: List[str]) -> List[Chunk]:
        """Retrieve full Chunk objects from ChromaDB by ID."""
        if not chunk_ids:
            return []

        try:
            result = self.collection.get(ids=chunk_ids)
            chunks = []

            for idx, cid in enumerate(result['ids']):
                metadata = result['metadatas'][idx]
                chunks.append(Chunk(
                    chunk_id=cid,
                    content=result['documents'][idx],
                    doc_name=metadata['doc_name'],
                    page_number=metadata['page_number'],
                    chunk_type=metadata['chunk_type']
                ))

            return chunks

        except Exception as e:
            logger.error(f"Failed to fetch chunks: {e}")
            return []

    def clear(self):
        """Clear all indexed data."""
        logger.info("Clearing retriever data")
        self.collection.delete(ids=self._bm25_chunk_ids)
        self._bm25_chunk_ids = []
        self._bm25_texts = []
        self._bm25 = None
        self._doc_names = {}
        self.last_scores = {}
