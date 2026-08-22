from functools import lru_cache
from typing import Tuple

COMPARISON_KEYWORDS = [
    "compare", "versus", "vs", "vs.", "difference", "between",
    "which", "better", "worse", "outperform", "underperform",
    "against", "than"
]

CALCULATION_KEYWORDS = [
    "ratio", "growth", "yoy", "year-over-year", "margin",
    "p/e", "pe", "debt-to-equity", "debt to equity",
    "percentage", "percent", "%", "change", "increase", "decrease",
    "return on equity", "roe", "return on assets", "roa",
    "current ratio", "quick ratio", "working capital",
    "ebitda", "operating margin", "net margin", "gross margin",
    "calculate", "computed", "derived"
]


@lru_cache(maxsize=1000)
def route_query(question: str) -> str:
    q_lower = question.lower()

    if any(kw in q_lower for kw in COMPARISON_KEYWORDS):
        if any(word in q_lower for word in ["and", "vs", "versus", "between"]):
            return "comparison"

    if any(kw in q_lower for kw in CALCULATION_KEYWORDS):
        return "calculation"

    return "lookup"


def route_query_with_confidence(question: str) -> Tuple[str, float]:
    q_lower = question.lower()

    calc_match = any(kw in q_lower for kw in CALCULATION_KEYWORDS)
    comp_match = any(kw in q_lower for kw in COMPARISON_KEYWORDS)

    if comp_match and calc_match:
        return "calculation", 0.80
    if comp_match:
        return "comparison", 0.85
    if calc_match:
        return "calculation", 0.80

    return "lookup", 0.60
