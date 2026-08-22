import hashlib
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

import camelot
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PageTable:
    page_number: int
    table_index: int
    markdown: str
    doc_name: str
    df: pd.DataFrame = None
    quality_score: float = 0.0
    is_valid: bool = True


def df_to_markdown_safe(df: pd.DataFrame, index: bool = False) -> str:
    """Convert DataFrame to markdown with fallback."""
    try:
        return df.to_markdown(index=index)
    except Exception as e:
        logger.warning(f"Markdown conversion failed: {e}")
        # Fallback to pipe-separated format
        return df.to_csv(index=index, sep='|').replace(', ', ' | ')


def score_table_quality(df: pd.DataFrame) -> float:
    """Score table quality based on structure and content."""
    if len(df) < 2 or len(df.columns) < 2:
        return 0.0

    # Check for numeric content
    try:
        df_clean = df.replace({'\$': '', ',': '', '%': '', '\(': '', '\)': '', '-': ''}, regex=True)
        df_clean = df_clean.replace('', '0')
        numeric_mask = df_clean.applymap(lambda x: str(x).replace('.', '').isdigit())
        numeric_ratio = numeric_mask.mean().mean()
    except:
        numeric_ratio = 0.0

    # Check for financial keywords
    keywords = ['revenue', 'income', 'margin', 'profit', 'earnings', 'share', 'dividend',
                'quarter', 'fy', 'sales', 'cost', 'expense', 'asset', 'liability', 'equity']
    df_str = df.astype(str).apply(lambda x: ' '.join(x), axis=1)
    keyword_score = sum(any(kw in text.lower() for kw in keywords) for text in df_str) / max(len(df_str), 1)

    return numeric_ratio * 0.6 + keyword_score * 0.4


def extract_tables(
    pdf_path: str,
    doc_name: Optional[str] = None,
    flavor: str = "lattice",
    pages: str = "all",
    min_quality: float = 0.2,
    deduplicate: bool = True,
    cache_dir: Optional[str] = "./data/cache",
) -> List[PageTable]:
    """
    Extract tables from a PDF using Camelot.

    Args:
        pdf_path: Path to the PDF file
        doc_name: Document name (default: filename without extension)
        flavor: 'lattice' or 'stream'
        pages: Page range to extract from
        min_quality: Minimum quality score to include a table
        deduplicate: Remove duplicate tables
        cache_dir: Directory to cache extracted tables (None = no caching)
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if doc_name is None:
        doc_name = pdf_path.stem

    # Check cache
    if cache_dir:
        cache_path = Path(cache_dir) / f"{pdf_path.stem}_tables.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    cached = pickle.load(f)
                    if cached and cached[0].doc_name == doc_name:
                        logger.info(f"Loaded {len(cached)} tables from cache")
                        return cached
            except Exception as e:
                logger.warning(f"Cache read failed: {e}")

    results = []
    seen_hashes = set() if deduplicate else None

    try:
        # Try specified flavor
        logger.info(f"Extracting tables with {flavor} flavor")
        tables = camelot.read_pdf(str(pdf_path), pages=pages, flavor=flavor)

        # If no tables and using lattice, try stream
        if len(tables) == 0 and flavor == "lattice":
            logger.warning("No tables found with lattice, trying stream")
            tables = camelot.read_pdf(str(pdf_path), pages=pages, flavor="stream")

    except Exception as e:
        logger.error(f"Table extraction failed: {e}")
        # Try fallback flavors
        if flavor != "stream":
            try:
                logger.info("Trying stream fallback")
                tables = camelot.read_pdf(str(pdf_path), pages=pages, flavor="stream")
            except Exception as e2:
                logger.error(f"Stream fallback also failed: {e2}")
                return []
        else:
            return []

    # Process tables
    page_counters = defaultdict(int)

    for t in tables:
        page_num = int(t.page)
        idx = page_counters[page_num]
        page_counters[page_num] += 1

        # Convert to markdown
        md = df_to_markdown_safe(t.df)

        # Quality check
        quality = score_table_quality(t.df)
        if quality < min_quality:
            logger.debug(f"Skipping table p{page_num} idx{idx}: quality {quality:.2f} < {min_quality}")
            continue

        # Deduplicate
        if deduplicate:
            content_hash = hashlib.md5(md.encode()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

        results.append(
            PageTable(
                page_number=page_num,
                table_index=idx,
                markdown=md,
                doc_name=doc_name,
                df=t.df.copy() if hasattr(t, 'df') else None,
                quality_score=quality,
                is_valid=True,
            )
        )

    logger.info(f"Extracted {len(results)} valid tables from {doc_name}")

    # Cache the result
    if cache_dir and results:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path / f"{pdf_path.stem}_tables.pkl", 'wb') as f:
                pickle.dump(results, f)
            logger.info(f"Cached tables to {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to cache tables: {e}")

    return results


def extract_tables_with_context(
    pdf_path: str,
    doc_name: Optional[str] = None,
    flavor: str = "lattice",
) -> List[Dict]:
    """
    Extract tables along with surrounding text context.
    Useful for preserving table titles and references.
    """
    import fitz

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if doc_name is None:
        doc_name = pdf_path.stem

    # Extract tables first
    tables = extract_tables(pdf_path, doc_name, flavor, cache_dir=None)

    # Add context from surrounding text
    with fitz.open(pdf_path) as pdf:
        for table in tables:
            page = pdf[table.page_number - 1]
            page_text = page.get_text()

            # Find table's approximate position
            # This is complex - for now, just get text around the table index
            # A better approach would use the table's bounding box from Camelot
            lines = page_text.split('\n')
            table_start = max(0, table.table_index * 10)  # Rough estimate
            context_start = max(0, table_start - 5)
            context_end = min(len(lines), table_start + 10)

            context = '\n'.join(lines[context_start:context_end])
            table.context = context

    return [{'table': t, 'context': getattr(t, 'context', '')} for t in tables]
