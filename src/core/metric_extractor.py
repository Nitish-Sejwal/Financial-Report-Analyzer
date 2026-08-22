import json
import logging
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any

from src.core.llm_client import LLMClient
from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a precise financial data extraction engine specialized in Indian company reports.

Extract ALL financial metrics you can find. Respond with a JSON object containing any of these metrics:

IMPORTANT: Indian companies use INR (Indian Rupees) and units like Crore (1 Crore = 10 Million) and Lakh.

{
  "revenue": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "net_income": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "gross_profit": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "operating_income": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "ebitda": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "eps": {"value": number, "unit": "INR", "period": "FY2025"},
  "gross_margin": {"value": number, "unit": "percent", "period": "FY2025"},
  "operating_margin": {"value": number, "unit": "percent", "period": "FY2025"},
  "net_margin": {"value": number, "unit": "percent", "period": "FY2025"},
  "current_ratio": {"value": number, "unit": "ratio", "period": "FY2025"},
  "debt_to_equity": {"value": number, "unit": "ratio", "period": "FY2025"},
  "return_on_equity": {"value": number, "unit": "percent", "period": "FY2025"},
  "return_on_assets": {"value": number, "unit": "percent", "period": "FY2025"},
  "free_cash_flow": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "total_assets": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "total_liabilities": {"value": number, "unit": "INR Crore", "period": "FY2025"},
  "shareholder_equity": {"value": number, "unit": "INR Crore", "period": "FY2025"}
}

CRITICAL RULES:
1. Look for numbers in both text AND tables
2. Pay special attention to financial statement sections (Income Statement, Balance Sheet, Cash Flow)
3. For Indian companies, numbers are often in CRORE (1 Crore = 10,000,000)
4. If you see "Total Income" or "Revenue from Operations" → that's revenue
5. If you see "Profit After Tax" or "Net Profit" → that's net_income
6. Use null for any metric you cannot find with certainty

Respond with ONLY the JSON object, no other text, no markdown code fences."""


# Extra Indian-report-specific patterns, merged in alongside the main
# per-metric pattern lists below rather than living as a second,
# competing extractor.
INDIAN_METRIC_PATTERNS: Dict[str, List[str]] = {
    "revenue": [
        r"Revenue[:\s]*([\d,.]+)\s*(?:Crore|Cr|crore)",
        r"Total Income[:\s]*([\d,.]+)\s*(?:Crore|Cr)",
        r"Revenue from Operations[:\s]*([\d,.]+)",
    ],
    "net_income": [
        r"Net Income[:\s]*([\d,.]+)\s*(?:Crore|Cr)",
        r"Profit After Tax[:\s]*([\d,.]+)",
        r"PAT[:\s]*([\d,.]+)",
    ],
    "operating_margin": [
        r"Operating Margin[:\s]*([\d.]+)%",
        r"Operating Profit Margin[:\s]*([\d.]+)%",
    ],
}


def _parse_indian_number(match: "re.Match") -> Optional[float]:
    """Parse a regex match's captured number + unit into a float, applying
    the Crore/Lakh/Million/Billion/Thousand multiplier if present."""
    if not match:
        return None

    num_str = match.group(1).replace(',', '').strip()
    unit = match.group(2).lower() if match.lastindex and match.lastindex >= 2 and match.group(2) else ''

    multiplier = 1
    if 'crore' in unit or 'cr' in unit:
        multiplier = 10_000_000  # 1 Crore = 10 Million
    elif 'lakh' in unit or 'l' in unit:
        multiplier = 100_000      # 1 Lakh = 100,000
    elif 'million' in unit or 'mn' in unit or 'm' in unit:
        multiplier = 1_000_000
    elif 'billion' in unit or 'bn' in unit or 'b' in unit:
        multiplier = 1_000_000_000
    elif 'thousand' in unit or 'k' in unit:
        multiplier = 1_000

    try:
        return float(num_str) * multiplier
    except (ValueError, TypeError):
        return None


def extract_metrics_regex(text: str) -> Dict[str, float]:
    """Extract financial metrics from raw text using regex patterns.

    Combines the general (unit-aware, Crore/Lakh/Million/Billion) patterns
    with the Indian-report-specific patterns in INDIAN_METRIC_PATTERNS.
    First matching pattern per metric wins.
    """
    results: Dict[str, float] = {}

    revenue_patterns = [
        r'(?:Total Revenue|Revenue from Operations|Sales|Revenue)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn|Thousand|k))?)',
        r'(?:Revenue|Sales|Income)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:Total Income|Operating Income)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in revenue_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['revenue'] = val
                break

    # Net Income patterns
    net_income_patterns = [
        r'(?:Net Income|Net Profit|Profit After Tax|PAT)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:Net Profit|Profit for the year)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
        r'(?:Earnings|Net Earnings)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in net_income_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['net_income'] = val
                break

    operating_income_patterns = [
        r'(?:Operating Income|Operating Profit|EBIT)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:PBIT|Profit Before Interest & Tax)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in operating_income_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['operating_income'] = val
                break

    ebitda_patterns = [
        r'(?:EBITDA)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:EBITDA|Operating EBITDA)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in ebitda_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['ebitda'] = val
                break

    debt_to_equity_patterns = [
        r'(?:Debt to Equity|Debt-Equity Ratio)[\s:]*([\d.]+)',
        r'(?:Debt to Equity Ratio)[\s\w]*([\d.]+)',
    ]

    for pattern in debt_to_equity_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                results['debt_to_equity'] = float(match.group(1))
                break
            except (ValueError, TypeError):
                pass

    op_margin_patterns = [
        r'(?:Operating Margin)[\s:]*([\d.]+)\s*%',
        r'(?:Operating Profit Margin)[\s\w]*([\d.]+)\s*%',
    ]

    for pattern in op_margin_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                results['operating_margin'] = float(match.group(1))
                break
            except (ValueError, TypeError):
                pass

    net_margin_patterns = [
        r'(?:Net Margin|Net Profit Margin)[\s:]*([\d.]+)\s*%',
        r'(?:Net Profit Margin)[\s\w]*([\d.]+)\s*%',
    ]

    for pattern in net_margin_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                results['net_margin'] = float(match.group(1))
                break
            except (ValueError, TypeError):
                pass

    current_ratio_patterns = [
        r'(?:Current Ratio)[\s:]*([\d.]+)',
        r'(?:Current Ratio)[\s\w]*([\d.]+)',
    ]

    for pattern in current_ratio_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                results['current_ratio'] = float(match.group(1))
                break
            except (ValueError, TypeError):
                pass

    total_assets_patterns = [
        r'(?:Total Assets)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:Total Assets)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in total_assets_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['total_assets'] = val
                break

    equity_patterns = [
        r'(?:Shareholder Equity|Shareholders\' Funds|Total Equity)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:Net Worth|Equity)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in equity_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['shareholder_equity'] = val
                break

    fcf_patterns = [
        r'(?:Free Cash Flow|FCF)[\s:]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh|Million|mn|Billion|bn))?)',
        r'(?:Free Cash Flow)[\s\w]*₹[\s]*([\d,]+(?:\s*(?:Crore|cr|Lakh|lakh))?)',
    ]

    for pattern in fcf_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = _parse_indian_number(match)
            if val:
                results['free_cash_flow'] = val
                break

    # Fill in anything still missing using the Indian-report-specific
    # patterns (only if the general patterns above didn't already find it).
    for metric, patterns in INDIAN_METRIC_PATTERNS.items():
        if metric in results:
            continue
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    results[metric] = float(match.group(1).replace(',', ''))
                    break
                except (ValueError, TypeError):
                    pass

    return results


def find_financial_sections(chunks: List[Chunk]) -> Dict[str, List[Chunk]]:
    sections = {
        'income_statement': [],
        'balance_sheet': [],
        'cash_flow': [],
        'ratios': [],
        'other': []
    }

    income_keywords = ['income statement', 'profit and loss', 'statement of profit',
                       'revenue', 'net income', 'operating income', 'ebitda']

    balance_keywords = ['balance sheet', 'statement of financial position',
                        'assets', 'liabilities', 'equity', 'shareholder']

    cashflow_keywords = ['cash flow', 'statement of cash flows',
                         'operating cash flow', 'free cash flow']

    ratio_keywords = ['ratio', 'margin', 'return on', 'debt to equity', 'current ratio']

    for chunk in chunks:
        text_lower = chunk.content.lower()

        if any(kw in text_lower for kw in income_keywords):
            sections['income_statement'].append(chunk)
        elif any(kw in text_lower for kw in balance_keywords):
            sections['balance_sheet'].append(chunk)
        elif any(kw in text_lower for kw in cashflow_keywords):
            sections['cash_flow'].append(chunk)
        elif any(kw in text_lower for kw in ratio_keywords):
            sections['ratios'].append(chunk)
        else:
            sections['other'].append(chunk)

    return sections


@dataclass
class MetricValue:
    value: Optional[float]
    unit: Optional[str]
    period: Optional[str]

    def is_valid(self) -> bool:
        return self.value is not None


@dataclass
class ExtractedMetrics:
    doc_name: str
    metrics: Dict[str, MetricValue] = field(default_factory=dict)

    def get(self, key: str) -> Optional[MetricValue]:
        return self.metrics.get(key)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "metrics": {
                k: {"value": v.value, "unit": v.unit, "period": v.period}
                for k, v in self.metrics.items()
            }
        }


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_number(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if '(' in value and ')' in value:
            value = '-' + value.replace('(', '').replace(')', '')
        if value.endswith('-'):
            value = '-' + value[:-1]

        cleaned = re.sub(r'[$,%]', '', value)

        upper = cleaned.upper()
        multiplier = 1

        if 'CRORE' in upper or 'CR' in upper:
            multiplier = 10_000_000
            upper = re.sub(r'CRORE|CR', '', upper)
        elif 'LAKH' in upper or 'L' in upper:
            multiplier = 100_000
            upper = re.sub(r'LAKH|L', '', upper)
        elif 'BILLION' in upper or 'BN' in upper or 'B' in upper:
            multiplier = 1_000_000_000
            upper = re.sub(r'BILLION|BN|B', '', upper)
        elif 'MILLION' in upper or 'MN' in upper or 'M' in upper:
            multiplier = 1_000_000
            upper = re.sub(r'MILLION|MN|M', '', upper)
        elif 'THOUSAND' in upper or 'K' in upper:
            multiplier = 1_000
            upper = re.sub(r'THOUSAND|K', '', upper)

        try:
            return float(upper.strip()) * multiplier
        except ValueError:
            return None
    return None


def normalize_unit(unit: str) -> str:
    if not unit:
        return "unknown"
    unit = unit.lower().strip()

    if unit in ['usd', 'dollars', '$', 'dollar']:
        return "USD"
    if unit in ['inr', 'rupees', 'rs', '₹']:
        return "INR"

    if unit in ['crore', 'cr']:
        return "INR Crore"
    if unit in ['lakh', 'l']:
        return "INR Lakh"

    if unit in ['m', 'million', 'millions']:
        return "Millions"
    if unit in ['b', 'billion', 'billions']:
        return "Billions"
    if unit in ['%', 'percent', 'percentage']:
        return "percent"

    return unit


def normalize_period(period: str) -> str:
    if not period:
        return "unknown"
    period = period.strip()
    year_match = re.search(r'20\d{2}', period)
    if year_match:
        year = year_match.group()
        if 'Q' in period.upper() or 'quarter' in period.lower():
            quarter_match = re.search(r'[Qq](\d)', period)
            if quarter_match:
                return f"Q{quarter_match.group(1)} {year}"
        if 'fy' in period.lower() or 'fiscal' in period.lower():
            return f"FY{year}"
        if 'mar' in period.lower():
            return f"FY{year} (Mar)"
        return year
    return period


def _format_chunk_for_extraction(chunk: Chunk) -> str:
    if chunk.chunk_type == 'table' and hasattr(chunk, 'df') and chunk.df is not None:
        columns = chunk.df.columns.tolist()
        return f"[TABLE - page {chunk.page_number}] (Columns: {columns})\n{chunk.content}"
    return f"[TEXT - page {chunk.page_number}]\n{chunk.content}"


def extract_metrics(
    doc_name: str,
    chunks: List[Chunk],
    llm_client: LLMClient,
    max_chunks: int = 50,
    cache_dir: Optional[str] = "./data/metric_cache",
    default_period: str = "unknown",
) -> ExtractedMetrics:

    if cache_dir:
        cache_path = Path(cache_dir) / f"{doc_name}_metrics.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    cached = pickle.load(f)
                    logger.info(f"Loaded metrics from cache: {cache_path}")
                    return cached
            except Exception as e:
                logger.warning(f"Cache read failed: {e}")

    sections = find_financial_sections(chunks)

    logger.info(f"Found sections: Income Statement: {len(sections['income_statement'])}, "
                f"Balance Sheet: {len(sections['balance_sheet'])}, "
                f"Cash Flow: {len(sections['cash_flow'])}, "
                f"Ratios: {len(sections['ratios'])}")

    scored_chunks = []

    section_scores = {
        'income_statement': 10,
        'balance_sheet': 10,
        'cash_flow': 10,
        'ratios': 8,
        'other': 1
    }

    for section, section_chunks in sections.items():
        score = section_scores.get(section, 1)
        for c in section_chunks:
            table_bonus = 5 if c.chunk_type == 'table' else 0
            scored_chunks.append((score + table_bonus, c))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    top_chunks = [c for _, c in scored_chunks[:max_chunks]]

    logger.info(f"Selected {len(top_chunks)} chunks for extraction")
    logger.info("Attempting regex-based metric extraction...")

    combined_text = "\n\n".join(c.content for c in top_chunks)

    regex_metrics = extract_metrics_regex(combined_text)
    logger.info(f"Regex found: {len(regex_metrics)} metrics")

    # Try to detect a reporting period straight from the text so we're not
    # hardcoding one — falls back to default_period if nothing is found.
    period_match = re.search(
        r'(?:FY|F\.Y\.)\s*20\d{2}(?:-\d{2,4})?|Q[1-4]\s*(?:FY)?\s*20\d{2}|20\d{2}-\d{2,4}',
        combined_text,
        re.IGNORECASE,
    )
    detected_period = normalize_period(period_match.group()) if period_match else default_period

    llm_metrics = {}

    if llm_client:
        try:
            logger.info("Attempting LLM-based metric extraction...")

            context_parts = []
            for section, section_chunks in sections.items():
                if section_chunks:
                    context_parts.append(f"\n=== {section.upper()} ===\n")
                    for c in section_chunks[:5]:
                        context_parts.append(_format_chunk_for_extraction(c))

            context = "\n\n".join(context_parts[:20])

            response = llm_client.generate(
                prompt=context,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
            )

            try:
                data = json.loads(_strip_code_fences(response.text))
                for key, value in data.items():
                    if isinstance(value, dict) and value.get('value'):
                        llm_metrics[key] = {
                            "value": parse_number(value.get('value')),
                            "unit": value.get('unit'),
                            "period": value.get('period'),
                        }
                    elif isinstance(value, (int, float, str)):
                        llm_metrics[key] = {
                            "value": parse_number(value),
                            "unit": None,
                            "period": None,
                        }
                logger.info(f"LLM found: {len(llm_metrics)} metrics")
            except json.JSONDecodeError as e:
                logger.warning(f"LLM JSON parsing failed: {e}")

        except Exception as e:
            logger.warning(f"LLM extraction failed: {e}")

    merged_metrics = {}

    is_money_metric = lambda key: any(kw in key for kw in ("income", "revenue", "asset", "equity", "flow", "ebitda"))

    for key, value in regex_metrics.items():
        if value is not None:
            merged_metrics[key] = MetricValue(
                value=value,
                unit=normalize_unit("crore") if is_money_metric(key) else "ratio/percent",
                period=detected_period,
            )

    for key, meta in llm_metrics.items():
        if key not in merged_metrics and meta["value"] is not None:
            merged_metrics[key] = MetricValue(
                value=meta["value"],
                unit=normalize_unit(meta["unit"]) if meta["unit"] else "unknown",
                period=normalize_period(meta["period"]) if meta["period"] else detected_period,
            )

    if not merged_metrics:
        logger.warning("No metrics found with regex or LLM, trying fallback...")
        all_text = "\n\n".join(c.content for c in chunks[:100])
        fallback_metrics = extract_metrics_regex(all_text)
        for key, value in fallback_metrics.items():
            if value is not None:
                merged_metrics[key] = MetricValue(
                    value=value,
                    unit=normalize_unit("crore") if is_money_metric(key) else "ratio/percent",
                    period=detected_period,
                )

    result = ExtractedMetrics(doc_name=doc_name, metrics=merged_metrics)

    logger.info(f"Final extraction: {len(merged_metrics)} metrics found for {doc_name}")

    for key, val in merged_metrics.items():
        logger.info(f"  {key}: {val.value} {val.unit}")

    if cache_dir:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path / f"{doc_name}_metrics.pkl", 'wb') as f:
                pickle.dump(result, f)
            logger.info(f"Cached metrics to {cache_path}")
        except Exception as e:
            logger.warning(f"Cache write failed: {e}")

    return result


def validate_extraction(metrics: ExtractedMetrics) -> Dict[str, Any]:
    required = ['revenue', 'net_income']
    missing = []

    for req in required:
        m = metrics.get(req)
        if m is None or m.value is None:
            missing.append(req)

    return {
        "success": len(missing) == 0,
        "missing": missing,
        "total_metrics": len(metrics.metrics),
    }
