
import re
import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from src.ingestion.text_extractor import PageText
from src.core.metric_extractor import ExtractedMetrics

logger = logging.getLogger(__name__)


class Severity(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class RedFlag:
    title: str
    detail: str
    severity: Severity
    source: str  # "metric" or "language"
    page_number: Optional[int] = None


def _check_metric_flags(metrics: ExtractedMetrics) -> List[RedFlag]:
    flags: List[RedFlag] = []

    def val(key: str) -> Optional[float]:
        m = metrics.get(key)
        return m.value if m and m.value is not None else None

    net_margin = val("net_margin")
    if net_margin is not None and net_margin < 0:
        flags.append(RedFlag(
            title="Negative net margin",
            detail=f"Net margin is {net_margin:.1f}% -- the company reported a net loss relative to revenue.",
            severity=Severity.HIGH,
            source="metric",
        ))

    operating_margin = val("operating_margin")
    if operating_margin is not None and operating_margin < 0:
        flags.append(RedFlag(
            title="Negative operating margin",
            detail=f"Operating margin is {operating_margin:.1f}% -- core operations are unprofitable before financing/tax effects.",
            severity=Severity.HIGH,
            source="metric",
        ))

    debt_to_equity = val("debt_to_equity")
    if debt_to_equity is not None and debt_to_equity > 2.0:
        flags.append(RedFlag(
            title="High leverage",
            detail=f"Debt-to-equity ratio is {debt_to_equity:.2f}, above the commonly-used 2.0 caution threshold.",
            severity=Severity.MEDIUM,
            source="metric",
        ))

    current_ratio = val("current_ratio")
    if current_ratio is not None and current_ratio < 1.0:
        flags.append(RedFlag(
            title="Potential liquidity strain",
            detail=f"Current ratio is {current_ratio:.2f} (below 1.0) -- current liabilities exceed current assets.",
            severity=Severity.MEDIUM,
            source="metric",
        ))

    fcf = val("free_cash_flow")
    net_income = val("net_income")
    if fcf is not None and net_income is not None and fcf < 0 and net_income > 0:
        flags.append(RedFlag(
            title="Positive earnings, negative free cash flow",
            detail=(
                f"Net income is positive (${net_income:,.0f}) but free cash flow is negative "
                f"(${fcf:,.0f}) -- earnings quality worth scrutinizing, since profit isn't converting to cash."
            ),
            severity=Severity.MEDIUM,
            source="metric",
        ))

    roe = val("return_on_equity")
    if roe is not None and roe < 0:
        flags.append(RedFlag(
            title="Negative return on equity",
            detail=f"ROE is {roe:.1f}% -- shareholders' equity is being eroded rather than grown.",
            severity=Severity.HIGH,
            source="metric",
        ))

    return flags


LANGUAGE_FLAGS = {
    r"going concern": (Severity.HIGH, "Going concern language"),
    r"material weakness(es)?": (Severity.HIGH, "Material weakness in internal controls"),
    r"restat(ed|ement)": (Severity.MEDIUM, "Financial restatement"),
    r"covenant (breach|violation|default)": (Severity.HIGH, "Debt covenant breach"),
    r"significant doubt": (Severity.HIGH, "Significant doubt about ability to continue"),
    r"auditor (resign\w*|dismissal)": (Severity.HIGH, "Auditor resignation/dismissal"),
    r"sec investigation": (Severity.HIGH, "SEC investigation"),
    r"impairment charge": (Severity.LOW, "Asset impairment charge"),
    r"related.party transaction": (Severity.LOW, "Related-party transaction"),
    r"delisting": (Severity.HIGH, "Delisting risk"),
}
_PATTERN_LIST = list(LANGUAGE_FLAGS.items())

def _check_language_flags(pages, context_chars=120):
    flags = []
    seen = set()

    FP_CONTEXTS = [
        "risk factor", "forward-looking", "could result in",
        "may be", "under certain circumstances", "if we fail",
        "potentially", "in the event of", "forward-looking statement",
        "management's discussion", "risk management"
    ]

    for page in pages:
        if not page.text:
            continue
        for pattern, (severity, label) in _PATTERN_LIST:
            for m in re.finditer(pattern, page.text, re.IGNORECASE):
                key = (label, page.page_number)
                if key in seen:
                    continue

                # Skip false positive contexts
                start = max(0, m.start() - 60)
                end = min(len(page.text), m.end() + 60)
                snippet = page.text[start:end].lower()

                if any(ctx in snippet for ctx in FP_CONTEXTS):
                    continue  # Skip - it's a false positive

                seen.add(key)
                flags.append(RedFlag(
                    title=label,
                    detail=f"...{page.text[start:end].strip()}...",
                    severity=severity,
                    source="language",
                    page_number=page.page_number
                ))

    return flags

def detect_red_flags(
    metrics: Optional[ExtractedMetrics] = None,
    pages: Optional[List[PageText]] = None,
) -> List[RedFlag]:
    flags: List[RedFlag] = []

    if metrics is not None:
        flags.extend(_check_metric_flags(metrics))
    if pages:
        flags.extend(_check_language_flags(pages))

    severity_order = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}
    flags.sort(key=lambda f: severity_order[f.severity])
    return flags
