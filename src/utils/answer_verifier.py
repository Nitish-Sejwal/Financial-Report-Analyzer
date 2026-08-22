
import re
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

from src.ingestion.chunker import Chunk
from src.core.metric_extractor import ExtractedMetrics, parse_number
from src.utils.calculator import get_available_calculators

logger = logging.getLogger(__name__)

NUMBER_PATTERN = re.compile(
    r'''
    (?:[\$\€\£\₹])?
    (?:\(?
    -?\d{1,3}(?:,\d{3})*
    |
    -?\d+
    (?:\.\d+)?
    )\)?
    \s*
    (?:%|percent|million|billion|thousand|crore|lakh|Cr|L|M|B|K|mn|bn)?
    ''',
    re.VERBOSE | re.IGNORECASE
)
ABS_TOLERANCE = 0.05
REL_TOLERANCE = 0.01  # 1%

CALCULATION_MAP: Dict[str, Tuple[str, List[str]]] = {
    "operating margin": ("operating_margin", ["operating_income", "revenue"]),
    "net profit margin": ("net_margin", ["net_income", "revenue"]),
    "net margin": ("net_margin", ["net_income", "revenue"]),
    "ebitda margin": ("ebitda_margin", ["ebitda", "revenue"]),
    "return on equity": ("return_on_equity", ["net_income", "shareholder_equity"]),
    "return on assets": ("return_on_assets", ["net_income", "total_assets"]),
    "roe": ("return_on_equity", ["net_income", "shareholder_equity"]),
    "roa": ("return_on_assets", ["net_income", "total_assets"]),
}


@dataclass
class NumberClaim:
    raw: str
    value: float
    is_percent: bool
    grounded: bool = False


@dataclass
class CalculationCheck:
    metric_name: str
    llm_value: float
    recomputed_value: float
    within_tolerance: bool
    tolerance_pct: float


@dataclass
class VerificationResult:
    claims: List[NumberClaim] = field(default_factory=list)
    grounded_count: int = 0
    total_count: int = 0
    grounding_ratio: float = 1.0
    calculation_check: Optional[CalculationCheck] = None

    @property
    def confidence_label(self) -> str:
        if self.calculation_check is not None and not self.calculation_check.within_tolerance:
            return "low"
        if self.total_count == 0:
            return "n/a"
        if self.grounding_ratio >= 0.9:
            return "high"
        if self.grounding_ratio >= 0.6:
            return "medium"
        return "low"


def _values_match(a: float, b: float) -> bool:
    if abs(a - b) <= ABS_TOLERANCE:
        return True
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom <= REL_TOLERANCE


def extract_number_claims(text: str, exclude_bare_years: bool = True) -> List[NumberClaim]:
    claims = []

    for m in NUMBER_PATTERN.finditer(text):
        raw = m.group().strip()
        if not raw:
            continue

        core = raw.strip("()%$ ").replace(",", "")

        if exclude_bare_years and re.fullmatch(r"(19|20)\d{2}", core):
            if "%" not in raw and "$" not in raw and "." not in raw:
                continue

        start = m.start()
        preceding = text[max(0, start - 6):start].lower()
        if "page" in preceding:
            continue

        value = parse_number(raw)
        if value is None:
            continue

        is_percent = "%" in raw or "percent" in raw.lower()
        claims.append(NumberClaim(raw=raw, value=value, is_percent=is_percent))

    return claims


def normalize_number(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value/1_000_000_000:.2f} billion"
    elif value >= 10_000_000:
        return f"{value/10_000_000:.2f} crore"
    elif value >= 100_000:
        return f"{value/100_000:.2f} lakh"
    else:
        return f"{value:.2f}"

def check_grounding(claims, context_text):

    context_cleaned = re.sub(r'[,\s₹$€£]', '', context_text.lower())

    context_lower = context_text.lower()

    for claim in claims:
        grounded = False

        for precision in [0, 1, 2]:
            val_str = f"{claim.value:.{precision}f}"
            if val_str in context_cleaned:
                grounded = True
                break

        if grounded:
            claim.grounded = True
            continue

        if claim.value >= 10_000_000:
            for precision in [0, 1, 2]:
                val_str = f"{claim.value/10_000_000:.{precision}f}"
                if val_str in context_cleaned:
                    grounded = True
                    break
            if grounded:
                claim.grounded = True
                continue

        if claim.value >= 100_000:
            for precision in [0, 1, 2]:
                val_str = f"{claim.value/100_000:.{precision}f}"
                if val_str in context_cleaned:
                    grounded = True
                    break
            if grounded:
                claim.grounded = True
                continue

        for precision in [0, 1, 2]:
            val_str = f"{claim.value:.{precision}f}"
            if val_str.replace('.', '') in context_lower:
                grounded = True
                break

        claim.grounded = grounded


def detect_calculation_type(question: str) -> Optional[Tuple[str, List[str]]]:
    q = question.lower()
    for label in sorted(CALCULATION_MAP, key=len, reverse=True):
        if label in q:
            return CALCULATION_MAP[label]
    return None


def verify_calculation(
    question: str,
    answer_claims: List[NumberClaim],
    metrics: ExtractedMetrics,
    tolerance_pct: float = 5.0,
) -> Optional[CalculationCheck]:
    match = detect_calculation_type(question)
    if not match:
        return None
    func_name, metric_keys = match

    values = []
    for key in metric_keys:
        m = metrics.get(key)
        if m is None or m.value is None:
            logger.debug(f"Can't verify '{func_name}': missing extracted metric '{key}'")
            return None
        values.append(m.value)

    calc_fn = get_available_calculators().get(func_name)
    if calc_fn is None:
        return None

    try:
        recomputed = calc_fn(*values)
    except (ValueError, ZeroDivisionError) as e:
        logger.debug(f"Recomputation of '{func_name}' failed: {e}")
        return None

    percent_claims = [c for c in answer_claims if c.is_percent] or answer_claims
    if not percent_claims:
        return None

    closest = min(percent_claims, key=lambda c: abs(c.value - recomputed))
    diff_pct = abs(closest.value - recomputed) / max(abs(recomputed), 1e-9) * 100

    return CalculationCheck(
        metric_name=func_name,
        llm_value=closest.value,
        recomputed_value=recomputed,
        within_tolerance=diff_pct <= tolerance_pct,
        tolerance_pct=tolerance_pct,
    )


def verify_answer(
    answer_text: str,
    chunks: List[Chunk],
    question: Optional[str] = None,
    metrics: Optional[ExtractedMetrics] = None,
) -> VerificationResult:

    context_text = "\n".join(c.content for c in chunks)
    claims = extract_number_claims(answer_text)
    check_grounding(claims, context_text)

    grounded = sum(1 for c in claims if c.grounded)
    total = len(claims)
    ratio = grounded / total if total else 1.0

    calc_check = None
    if question is not None and metrics is not None:
        calc_check = verify_calculation(question, claims, metrics)

    return VerificationResult(
        claims=claims,
        grounded_count=grounded,
        total_count=total,
        grounding_ratio=ratio,
        calculation_check=calc_check,
    )
