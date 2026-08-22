"""
Streamlit UI for the Financial Report Analyzer.
This is the main entry point for the app.
"""
import sys
import logging
from pathlib import Path

# Make imports work when running from anywhere
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from src.ingestion.text_extractor import extract_text_by_page
from src.ingestion.table_extractor import extract_tables
from src.ingestion.chunker import build_chunks
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.core.llm_client import LLMClient
from src.core.rag_chain import RAGPipeline
from src.core.metric_extractor import extract_metrics
from src.utils.red_flags import detect_red_flags, Severity


# --- Constants ---
DATA_DIR = Path("./data")
PDF_TEMP_DIR = DATA_DIR / "pdfs"


# --- Session State ---
def init_state():
    """Set up session state with defaults."""
    defaults = {
        "indexed_docs": [],
        "chat_history": [],
        "search_scope": "All documents"
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# --- UI Helpers ---
CONFIDENCE_BADGE = {
    "high": "🟢 High confidence",
    "medium": "🟡 Medium confidence",
    "low": "🔴 Low confidence",
    "n/a": "⚪ No numeric claims to verify",
}


SEVERITY_ICON = {
    Severity.HIGH: "🔴",
    Severity.MEDIUM: "🟡",
    Severity.LOW: "⚪",
}


def render_red_flags(doc_stem: str, flags: list) -> None:
    """Show a red-flag summary + detail expander for one indexed document."""
    if not flags:
        return

    high_count = sum(1 for f in flags if f.severity == Severity.HIGH)
    label = f"🚩 {len(flags)} flag(s)" + (f" — {high_count} high severity" if high_count else "")

    with st.expander(label):
        for f in flags:
            page_str = f" (p.{f.page_number})" if f.page_number else ""
            st.write(f"{SEVERITY_ICON[f.severity]} **{f.title}**{page_str}")
            st.caption(f.detail)


def render_verification(verification):
    """Show the grounding badge and, if run, the independent calculation check."""
    if verification is None:
        return

    st.caption(CONFIDENCE_BADGE.get(verification.confidence_label, ""))

    with st.expander("🔍 Verification details"):
        if verification.total_count == 0:
            st.write("No numeric claims found in the answer to check.")
        else:
            st.write(
                f"**Grounding:** {verification.grounded_count}/{verification.total_count} "
                f"numbers in the answer were found in the retrieved source text."
            )
            for claim in verification.claims:
                icon = "✅" if claim.grounded else "⚠️"
                st.write(f"{icon} `{claim.raw}`" + ("" if claim.grounded else " — not found in retrieved context"))

        calc = verification.calculation_check
        if calc is not None:
            st.divider()
            if calc.within_tolerance:
                st.write(
                    f"✅ **{calc.metric_name.replace('_', ' ').title()}** independently recomputed as "
                    f"{calc.recomputed_value:.2f}, matching the stated {calc.llm_value:.2f} "
                    f"(within {calc.tolerance_pct:.0f}%)."
                )
            else:
                st.warning(
                    f"⚠️ **{calc.metric_name.replace('_', ' ').title()}** mismatch: the answer states "
                    f"{calc.llm_value:.2f}, but independently recomputing it from extracted metrics "
                    f"gives {calc.recomputed_value:.2f}."
                )


def render_sources(sources, provider: str) -> None:
    """Sources list with a retrieval-explainability breakdown per chunk: which
    signal(s) found it (dense/keyword rank), how they fused, and where the
    cross-encoder reranker placed it."""
    with st.expander(f"📚 Sources ({provider})"):
        for src in sources:
            st.write(f"📄 {src.doc_name}, p.{src.page_number} ({src.chunk_type})")

            details = []
            if src.dense_rank is not None:
                details.append(f"dense #{src.dense_rank + 1}")
            if src.keyword_rank is not None:
                details.append(f"keyword #{src.keyword_rank + 1}")
            if src.fused_score is not None:
                details.append(f"fused {src.fused_score:.3f}")
            if src.rerank_score is not None:
                details.append(f"rerank {src.rerank_score:.3f}")
            if details:
                st.caption("↳ " + " · ".join(details))


def render_chat_message(entry):
    """Display a single chat message with its sources."""
    with st.chat_message("user"):
        st.write(entry["question"])
    
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry.get("query_type") == "comparison":
            docs = sorted({s.doc_name for s in entry["sources"]})
            st.caption("🆚 Comparing: " + ", ".join(docs))
        render_verification(entry.get("verification"))
        render_sources(entry["sources"], entry["provider"])


def render_sidebar():
    """Build the sidebar with upload and settings."""
    chain = get_pipeline()

    with st.sidebar:
        st.header("📁 Upload Reports")
        uploaded_files = st.file_uploader(
            "Drop PDFs here", 
            type="pdf", 
            accept_multiple_files=True
        )
        
        # Handle uploads
        if uploaded_files:
            new_files = [f for f in uploaded_files if f.name not in st.session_state.indexed_docs]
            if new_files:
                progress = st.progress(0)
                for idx, f in enumerate(new_files):
                    try:
                        with st.spinner(f"Processing {f.name}..."):
                            ingest_pdf(f, chain)
                            st.session_state.indexed_docs.append(f.name)
                        st.success(f"✅ {f.name}")
                    except Exception as e:
                        st.error(f"❌ {f.name}: {str(e)}")
                    progress.progress((idx + 1) / len(new_files))
                progress.empty()
        
        # Document list
        if st.session_state.indexed_docs:
            st.divider()
            st.subheader("📚 Indexed Documents")
            for name in st.session_state.indexed_docs:
                stem = Path(name).stem
                st.write(f"• {stem}")
                render_red_flags(stem, chain.red_flags_store.get(stem, []))
            if len(st.session_state.indexed_docs) >= 2:
                st.caption("💡 With 2+ documents uploaded, try asking a comparison question, e.g. \"Compare revenue between these reports.\"")
        
        # Search settings
        st.divider()
        doc_names = ["All documents"] + [Path(d).stem for d in st.session_state.indexed_docs]
        st.session_state.search_scope = st.selectbox(
            "🔍 Search in",
            doc_names,
            help="Limit search to a specific document"
        )
        
        # Utilities
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# --- Core Functions ---
@st.cache_resource
def get_pipeline():
    """Load the RAG pipeline. Models download on first call."""
    with st.spinner("Loading models (first time might take a minute)..."):
        retriever = HybridRetriever(persist_dir="./data/chroma_store")
        reranker = Reranker()
        llm = LLMClient()
        return RAGPipeline(retriever, reranker, llm)


def ingest_pdf(uploaded_file, chain: RAGPipeline) -> None:
    """Process a PDF, index it, and extract its metrics for calculation verification."""
    # Chunks are tagged with the stem (not the full filename) because the
    # sidebar's search-scope filter compares against Path(name).stem -- using
    # the raw filename here would make doc-scoped search silently match nothing.
    doc_name = Path(uploaded_file.name).stem
    PDF_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = PDF_TEMP_DIR / uploaded_file.name

    try:
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        pages = extract_text_by_page(str(temp_path), doc_name=doc_name)
        tables = extract_tables(str(temp_path), doc_name=doc_name)
        chunks = build_chunks(pages, tables)
        chain.retriever.index_chunks(chunks)
        chain.register_document(doc_name)

        try:
            metrics = extract_metrics(doc_name, chunks, chain.llm)
            chain.metrics_store[doc_name] = metrics
        except Exception as e:
            # Calculation verification is a bonus check -- don't fail the
            # whole upload if metric extraction has a bad day.
            metrics = None
            logging.getLogger(__name__).warning(f"Metric extraction failed for {doc_name}: {e}")

        try:
            # Language flags only need page text, so this still runs even if
            # metric extraction above failed (metrics=None is fine -- the
            # metric-threshold half of the check just gets skipped).
            chain.red_flags_store[doc_name] = detect_red_flags(metrics=metrics, pages=pages)
        except Exception as e:
            logging.getLogger(__name__).warning(f"Red flag detection failed for {doc_name}: {e}")

    finally:
        if temp_path.exists():
            temp_path.unlink()


# --- Main App ---
def main():
    st.set_page_config(
        page_title="Financial Report Analyzer",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 Financial Report Analyzer")
    st.caption("Upload 10-Ks and annual reports, ask questions, get cited answers.")
    
    init_state()
    render_sidebar()
    
    # Show chat history
    st.divider()
    for entry in st.session_state.chat_history:
        render_chat_message(entry)
    
    # Handle new question
    question = st.chat_input("Ask about your financial reports...")
    if question:
        if not st.session_state.indexed_docs:
            st.warning("⚠️ Upload at least one PDF first")
            return
        
        # Display user question
        with st.chat_message("user"):
            st.write(question)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                chain = get_pipeline()
                doc_filter = None if st.session_state.search_scope == "All documents" else st.session_state.search_scope
                result = chain.answer(question, doc_filter=doc_filter)
            
            st.write(result.answer)
            if result.query_type == "comparison":
                docs = sorted({s.doc_name for s in result.sources})
                st.caption("🆚 Comparing: " + ", ".join(docs))
            render_verification(result.verification)
            render_sources(result.sources, result.provider)
        
        # Save to history
        st.session_state.chat_history.append({
            "question": question,
            "answer": result.answer,
            "sources": result.sources,
            "provider": result.provider,
            "query_type": result.query_type,
            "verification": result.verification,
        })
        
        st.rerun()


if __name__ == "__main__":
    main()
