import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import fitz

logger = logging.getLogger(__name__)


@dataclass
class PageText:
    page_number: int
    text: str
    doc_name: str
    is_blank: bool = False
    char_count: int = 0


def extract_text_by_page(
    pdf_path: str,
    doc_name: Optional[str] = None,
    skip_blank_pages: bool = False,
    cache_dir: Optional[str] = "./data/cache",
    show_progress: bool = False,
) -> List[PageText]:

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if doc_name is None:
        doc_name = pdf_path.stem

    if cache_dir:
        cache_path = Path(cache_dir) / f"{pdf_path.stem}_pages.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    cached = pickle.load(f)
                    if cached and cached[0].doc_name == doc_name:
                        logger.info(f"Loaded {len(cached)} pages from cache: {cache_path}")
                        return cached
            except Exception as e:
                logger.warning(f"Cache read failed: {e}")

    pages = []
    try:
        with fitz.open(pdf_path) as pdf:
            total = len(pdf)
            logger.info(f"Extracting {total} pages from {pdf_path}")

            for i, page in enumerate(pdf):
                if show_progress and i % 10 == 0:
                    logger.info(f"Extracted {i+1}/{total} pages")

                raw_text = page.get_text("text").strip()
                is_blank = not raw_text

                if skip_blank_pages and is_blank:
                    continue

                pages.append(
                    PageText(
                        page_number=i + 1,
                        text=raw_text,
                        doc_name=doc_name,
                        is_blank=is_blank,
                        char_count=len(raw_text),
                    )
                )

    except fitz.fitz.FileNotFoundError:
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    except fitz.fitz.EmptyFileError:
        raise ValueError(f"PDF file is empty: {pdf_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from {pdf_path}: {e}")

    logger.info(f"Extracted {len(pages)} pages from {doc_name}")

    if cache_dir:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path / f"{pdf_path.stem}_pages.pkl", 'wb') as f:
                pickle.dump(pages, f)
            logger.info(f"Cached pages to {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to cache pages: {e}")

    return pages


def extract_text_with_layout(
    pdf_path: str,
    doc_name: Optional[str] = None,
) -> dict:

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if doc_name is None:
        doc_name = pdf_path.stem

    pages_data = []

    with fitz.open(pdf_path) as pdf:
        for i, page in enumerate(pdf):
            dict_data = page.get_text("dict")
            pages_data.append({
                "page_number": i + 1,
                "doc_name": doc_name,
                "blocks": dict_data.get("blocks", []),
                "width": page.rect.width,
                "height": page.rect.height,
            })

    return {"pages": pages_data, "metadata": pdf.metadata}
