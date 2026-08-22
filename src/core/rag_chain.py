import logging
import re
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Iterator

from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.core.llm_client import LLMClient
from src.core.metric_extractor import ExtractedMetrics
from src.utils.answer_verifier import verify_answer, VerificationResult
from src.utils.query_router import route_query

logger = logging.getLogger(__name__)


@dataclass
class Source:
    doc_name: str
    page_number: int
    chunk_type: str
    snippet: str = ""
    dense_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    fused_score: Optional[float] = None
    rerank_score: Optional[float] = None


@dataclass
class AnswerResult:
    answer: str
    sources: List[Source]
    provider: str
    query_type: str
    verification: Optional[VerificationResult] = None


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm_client: LLMClient,
        metrics_store: Optional[dict] = None,
        red_flags_store: Optional[dict] = None,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm_client

        self.metrics_store: Dict[str, ExtractedMetrics] = metrics_store if metrics_store is not None else {}
        self.red_flags_store: Dict[str, list] = red_flags_store if red_flags_store is not None else {}
        self.indexed_docs: List[str] = []
        self.max_context_tokens = 4000

        self._load_cached_metrics()

    def _load_cached_metrics(self):
        """Auto-load any cached metrics from ./data/metric_cache/"""
        cache_dir = Path("./data/metric_cache")
        if not cache_dir.exists():
            logger.debug("No metric cache directory found")
            return

        loaded = 0
        for metric_file in cache_dir.glob("*_metrics.pkl"):
            try:
                with open(metric_file, 'rb') as f:
                    metrics = pickle.load(f)

                doc_name = metrics.doc_name

                if doc_name not in self.metrics_store:
                    self.metrics_store[doc_name] = metrics
                    loaded += 1
                    logger.info(f"✅ Auto-loaded metrics: {doc_name} ({len(metrics.metrics)} metrics)")

                    for key, val in metrics.metrics.items():
                        if val.value is not None:
                            logger.debug(f"   - {key}: {val.value} {val.unit}")

            except Exception as e:
                logger.warning(f"Failed to auto-load {metric_file}: {e}")

        if loaded:
            logger.info(f"📊 Auto-loaded {loaded} metric set(s) from cache")
        else:
            logger.debug("No new metrics loaded from cache")

    def register_document(self, doc_name: str) -> None:
        if doc_name not in self.indexed_docs:
            self.indexed_docs.append(doc_name)
            self._load_metrics_for_doc(doc_name)

    def _load_metrics_for_doc(self, doc_name: str):
        cache_dir = Path("./data/metric_cache")
        if not cache_dir.exists():
            return

        metric_file = cache_dir / f"{doc_name}_metrics.pkl"
        if metric_file.exists() and doc_name not in self.metrics_store:
            try:
                with open(metric_file, 'rb') as f:
                    metrics = pickle.load(f)
                self.metrics_store[doc_name] = metrics
                logger.info(f"✅ Loaded metrics for: {doc_name} ({len(metrics.metrics)} metrics)")
            except Exception as e:
                logger.warning(f"Failed to load metrics for {doc_name}: {e}")

    def answer(self, question: str, doc_filter: Optional[str] = None) -> AnswerResult:
        query_type = self._classify_query(question)

        if query_type == "comparison" and not doc_filter:
            comparison_docs = self._resolve_comparison_docs(question)
            if len(comparison_docs) >= 2:
                return self._answer_comparison(question, comparison_docs)
            logger.info("Comparison question but fewer than 2 documents available -- falling back to lookup")
            query_type = "lookup"

        chunks, retrieval_debug = self._retrieve_chunks(question, doc_filter)
        context = self._build_context(chunks, query_type)
        prompt = self._build_prompt(question, context, query_type)

        response = self.llm.generate(prompt)

        # Clean the answer
        answer_text = self._clean_answer(response.text)

        # Self-correction for better accuracy
        if self._should_self_correct(question, answer_text):
            answer_text = self._self_correct(question, answer_text, chunks)

        sources = self._extract_sources(answer_text, chunks, retrieval_debug)

        doc_metrics = self.metrics_store.get(doc_filter) if doc_filter else None

        if doc_metrics is None and doc_filter is None and len(self.indexed_docs) == 1:
            doc_metrics = self.metrics_store.get(self.indexed_docs[0])

        verification = verify_answer(answer_text, chunks, question=question, metrics=doc_metrics)

        return AnswerResult(
            answer=answer_text,
            sources=sources,
            provider=response.provider,
            query_type=query_type,
            verification=verification,
        )

    def _resolve_comparison_docs(self, question: str) -> List[str]:
        if len(self.indexed_docs) < 2:
            return []

        q_lower = question.lower()
        mentioned = [d for d in self.indexed_docs if d.lower() in q_lower]
        if len(mentioned) >= 2:
            return mentioned

        return list(self.indexed_docs)

    def _answer_comparison(self, question: str, doc_names: List[str]) -> AnswerResult:
        per_doc_chunks: Dict[str, List[Chunk]] = {}
        all_chunks: List[Chunk] = []
        retrieval_debug: Dict[str, dict] = {}

        for doc in doc_names:
            doc_chunks, doc_debug = self._retrieve_chunks(question, doc_filter=doc)
            per_doc_chunks[doc] = doc_chunks
            all_chunks.extend(doc_chunks)
            retrieval_debug.update(doc_debug)

        context = self._build_comparison_context(per_doc_chunks)
        prompt = self._build_comparison_prompt(question, context, doc_names)

        response = self.llm.generate(prompt)
        answer_text = self._clean_answer(response.text)
        sources = self._extract_sources(answer_text, all_chunks, retrieval_debug)
        verification = verify_answer(answer_text, all_chunks, question=question)

        return AnswerResult(
            answer=answer_text,
            sources=sources,
            provider=response.provider,
            query_type="comparison",
            verification=verification,
        )

    def _build_comparison_context(self, per_doc_chunks: Dict[str, List[Chunk]]) -> str:
        sections = []
        for doc_name, chunks in per_doc_chunks.items():
            parts = [
                f"[{c.chunk_type.title()} - page {c.page_number}]\n{c.content}"
                for c in chunks
            ]
            doc_context = "\n\n".join(parts) if parts else "(no relevant content retrieved for this document)"
            sections.append(f"=== {doc_name} ===\n{doc_context}")

            metrics = self.metrics_store.get(doc_name)
            if metrics and metrics.metrics:
                metric_lines = [
                    f"  {name}: {m.value} {m.unit} ({m.period})"
                    for name, m in metrics.metrics.items() if m.is_valid()
                ]
                if metric_lines:
                    sections.append(f"[Extracted metrics for {doc_name}]\n" + "\n".join(metric_lines))

        combined = "\n\n".join(sections)
        return self._truncate_context(combined)

    def _build_comparison_prompt(self, question: str, context: str, doc_names: List[str]) -> str:
        sys_prompt = (
            "You are a financial analyst comparing multiple documents. The context below "
            f"is organized by document ({', '.join(doc_names)}). Give a brief per-document "
            "breakdown of the relevant figures, then a direct comparison. Cite the page "
            "number for every figure you state, and be explicit when a figure could not "
            "be found for one of the documents rather than guessing."
        )
        return f"{sys_prompt}\n\nContext:\n{context}\n\nQuestion: {question}"

    def answer_streaming(self, question: str, doc_filter: Optional[str] = None) -> Iterator[str]:
        query_type = self._classify_query(question)
        chunks, _ = self._retrieve_chunks(question, doc_filter)
        context = self._build_context(chunks, query_type)
        prompt = self._build_prompt(question, context, query_type)

        for token in self.llm.generate_stream(prompt):
            yield token

    def _classify_query(self, question: str) -> str:
        return route_query(question)

    def _retrieve_chunks(self, question: str, doc_filter: Optional[str]) -> Tuple[List[Chunk], Dict[str, dict]]:
        candidates = self.retriever.search(question, top_k=50, doc_filter=doc_filter)
        reranked = self.reranker.rerank(question, candidates, top_k=15)

        debug = {}
        for c in reranked:
            score = self.retriever.last_scores.get(c.chunk_id)
            debug[c.chunk_id] = {
                "dense_rank": score.dense_rank if score else None,
                "keyword_rank": score.keyword_rank if score else None,
                "fused_score": score.fused_score if score else None,
                "rerank_score": self.reranker.last_scores.get(c.chunk_id),
            }

        return reranked, debug

    def _build_context(self, chunks: List[Chunk], query_type: str) -> str:
        parts = []
        for c in chunks:
            if c.chunk_type == "table":
                parts.append(f"[Table - {c.doc_name}, page {c.page_number}]\n{c.content}")
            else:
                parts.append(f"[Text - {c.doc_name}, page {c.page_number}]\n{c.content}")

        context = "\n\n".join(parts)
        return self._truncate_context(context)

    def _build_prompt(self, question: str, context: str, query_type: str) -> str:
        base_prompt = """You are a precise financial analyst assistant.

CRITICAL INSTRUCTIONS:
1. ONLY use information from the context below.
2. For EVERY number, cite the page number: "Revenue was $67.5 billion (page 10)"
3. Write numbers EXACTLY as they appear in the context.
4. If a number doesn't appear in the context, say "The context does not provide this information."
5. If you're unsure, say "I cannot find this information."
6. Keep answers concise and directly answer the question.
7. Use bullet points for readability.

Context:
{context}

Question: {question}

Answer:"""

        # Add query-type specific instructions
        if query_type == "calculation":
            base_prompt = base_prompt + "\nShow your calculation step by step with the formula."
        elif query_type == "comparison":
            base_prompt = base_prompt + "\nCreate a clear comparison table."

        return base_prompt.format(context=context, question=question)

    def _truncate_context(self, context: str) -> str:
        words = context.split()
        if len(words) > self.max_context_tokens:
            truncated = ' '.join(words[:self.max_context_tokens])
            logger.warning(f"Truncated context from {len(words)} to {self.max_context_tokens} tokens")
            return truncated + "\n\n[Context truncated due to length]"
        return context

    def _extract_sources(self, answer: str, chunks: List[Chunk], retrieval_debug: Optional[Dict[str, dict]] = None) -> List[Source]:
        retrieval_debug = retrieval_debug or {}
        page_numbers = set(re.findall(r'page (\d+)', answer))
        selected = chunks if not page_numbers else [c for c in chunks if str(c.page_number) in page_numbers]

        sources = []
        for c in selected:
            d = retrieval_debug.get(c.chunk_id, {})
            sources.append(Source(
                doc_name=c.doc_name,
                page_number=c.page_number,
                chunk_type=c.chunk_type,
                dense_rank=d.get("dense_rank"),
                keyword_rank=d.get("keyword_rank"),
                fused_score=d.get("fused_score"),
                rerank_score=d.get("rerank_score"),
            ))
        return sources

    def _clean_answer(self, answer: str) -> str:
        answer = re.sub(r'\s+', ' ', answer).strip()

        # Fix common number formatting issues
        answer = re.sub(r'(\d+)\s*\.\s*(\d+)', r'\1.\2', answer)

        return answer

    def _should_self_correct(self, question: str, answer: str) -> bool:
        if len(answer) < 10:
            return True
        if "not sure" in answer.lower() or "may be" in answer.lower():
            return True
        if "page" not in answer.lower():
            return True
        return False

    def _self_correct(self, question: str, answer: str, chunks: List[Chunk]) -> str:
        context = "\n".join(c.content for c in chunks)
        correction_prompt = f"""
You are a verification expert. Check if the following answer is factually correct based on the context.

Context: {context}

Answer to verify: {answer}

Question: {question}

If the answer is incorrect or hallucinated, provide a corrected version.
If correct, just say "CORRECT".

Response:"""

        try:
            corrected = self.llm.generate(correction_prompt)
            if corrected.text != "CORRECT" and len(corrected.text) > 10:
                return corrected.text
        except:
            pass

        return answer
