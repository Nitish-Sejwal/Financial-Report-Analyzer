import hashlib
import re
import logging
from dataclasses import dataclass, field
from typing import Optional, List

import pandas as pd

from src.ingestion.text_extractor import PageText
from src.ingestion.table_extractor import PageTable

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 150
MIN_CHUNK_SIZE = 50


@dataclass
class Chunk:
    doc_name: str
    page_number: int
    chunk_type: str
    content: str
    chunk_id: str = field(default="")
    chunk_order: int = 0
    total_chunks_on_page: int = 0
    table_data: Optional[pd.DataFrame] = None

    def __post_init__(self):
        if not self.chunk_id:
            content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
            self.chunk_id = f"{self.doc_name}_p{self.page_number}_{self.chunk_type}_{content_hash}"


def _protect_abbreviations(text: str) -> str:
    patterns = [
        (r'\b(F\.Y\.|F.Y.)', 'FY___DOT___'),
        (r'\b(Mr\.|Mrs\.|Dr\.|Ms\.)', lambda m: m.group().replace('.', '___DOT___')),
        (r'\b(Inc\.|Corp\.|Co\.|Ltd\.|LLC\.|P\.C\.)', lambda m: m.group().replace('.', '___DOT___')),
        (r'\b(etc\.|e\.g\.|i\.e\.|vs\.|cf\.|et al\.)', lambda m: m.group().replace('.', '___DOT___')),
        (r'\b([A-Z]\.)', lambda m: m.group().replace('.', '___DOT___')),  # Single letter abbreviations
    ]

    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)

    return text


def _restore_abbreviations(text: str) -> str:
    return text.replace('___DOT___', '.')


def _split_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    if not text:
        return []

    text = re.sub(r"\s+", " ", text).strip()

    if len(text) < MIN_CHUNK_SIZE:
        return [text]

    protected = _protect_abbreviations(text)

    sentences = re.split(r"(?<=[.!?])\s+", protected)

    sentences = [_restore_abbreviations(s) for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks = []
    current = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        if current_len + sentence_len + 1 <= chunk_size:
            current.append(sentence)
            current_len += sentence_len + 1
        else:
            if current:
                chunks.append(" ".join(current))

            overlap_text = []
            overlap_len = 0
            for s in reversed(current):
                if overlap_len + len(s) + 1 <= overlap:
                    overlap_text.insert(0, s)
                    overlap_len += len(s) + 1
                else:
                    break

            current = overlap_text + [sentence]
            current_len = sum(len(s) + 1 for s in current)

    if current:
        chunks.append(" ".join(current))

    return chunks


def clean_table_header(markdown: str) -> str:
    lines = markdown.strip().split("\n")
    if len(lines) < 3:
        return markdown

    lines = [line for line in lines if line.strip()]

    if len(lines) < 3:
        return markdown

    first_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    first_row_numbers = all(c.isdigit() for c in first_cells if c)

    if first_row_numbers and len(lines) >= 4:
        sep_line = lines[1]
        new_header = lines[2]
        rest = lines[3:]
        return "\n".join([new_header, sep_line] + rest)

    sep_indices = [i for i, line in enumerate(lines) if set(line.strip()) <= set('|-:')]
    if len(sep_indices) > 1:
        first_sep = sep_indices[0]
        return "\n".join(lines[:first_sep+1] + lines[first_sep+2:])

    return markdown


def build_chunks(
    pages: List[PageText],
    tables: List[PageTable],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    include_table_context: bool = True,
    deduplicate: bool = True,
) -> List[Chunk]:
    chunks = []
    seen_hashes = set() if deduplicate else None

    page_nums = [p.page_number for p in pages]
    if len(page_nums) != len(set(page_nums)):
        logger.warning("Duplicate page numbers found, re-indexing")
        for idx, page in enumerate(pages, 1):
            page.page_number = idx

    for page in pages:
        text_pieces = _split_text(page.text, chunk_size, overlap)
        total = len(text_pieces)

        for order, piece in enumerate(text_pieces):
            if len(piece.strip()) < MIN_CHUNK_SIZE:
                continue

            if deduplicate:
                content_hash = hashlib.md5(piece.encode()).hexdigest()
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)

            chunks.append(
                Chunk(
                    doc_name=page.doc_name,
                    page_number=page.page_number,
                    chunk_type="text",
                    content=piece,
                    chunk_order=order,
                    total_chunks_on_page=total,
                )
            )

    for table in tables:
        cleaned = clean_table_header(table.markdown)

        if include_table_context:
            page = next((p for p in pages if p.page_number == table.page_number), None)
            if page:
                context = page.text[:500] if page.text else ""
                if context:
                    cleaned = f"{context}\n\n{cleaned}"

        if deduplicate:
            content_hash = hashlib.md5(cleaned.encode()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

        chunks.append(
            Chunk(
                doc_name=table.doc_name,
                page_number=table.page_number,
                chunk_type="table",
                content=cleaned,
                table_data=table.df if hasattr(table, 'df') else None,
            )
        )

    logger.info(f"Built {len(chunks)} chunks ({sum(1 for c in chunks if c.chunk_type == 'text')} text, "
                f"{sum(1 for c in chunks if c.chunk_type == 'table')} table)")

    return chunks
