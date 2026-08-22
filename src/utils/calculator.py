
from typing import Optional, Dict, Callable, Any
from functools import wraps

CALCULATOR_FUNCTIONS: Dict[str, Callable] = {}


def register_calculator(func: Callable) -> Callable:
    CALCULATOR_FUNCTIONS[func.__name__] = func
    return func


def validate_numeric(*args, names: list) -> None:
    for name, value in zip(names, args):
        if not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric, got {type(value)}")


def validate_positive(value: float, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative: {value}")


def safe_divide(numerator: float, denominator: float, default: Optional[float] = None) -> Optional[float]:
    if denominator == 0:
        return default
    return numerator / denominator


@register_calculator
def yoy_growth(current: float, previous: float, decimals: int = 2) -> float:

    validate_numeric(current, previous, names=['current', 'previous'])

    if previous == 0:
        raise ValueError(f"Cannot compute YoY growth: previous={previous}, current={current} (previous cannot be 0)")

    return round(((current - previous) / previous) * 100, decimals)


@register_calculator
def cagr(beginning_value: float, ending_value: float, periods: int, decimals: int = 2) -> float:

    validate_numeric(beginning_value, ending_value, names=['beginning_value', 'ending_value'])

    if beginning_value == 0:
        raise ValueError(f"Cannot compute CAGR: beginning_value={beginning_value} (cannot be 0)")
    if periods <= 0:
        raise ValueError(f"Periods must be positive: {periods}")

    return round(((ending_value / beginning_value) ** (1 / periods) - 1) * 100, decimals)


@register_calculator
def price_to_earnings(price: float, eps: float, decimals: int = 2) -> float:
    validate_numeric(price, eps, names=['price', 'eps'])

    if eps == 0:
        raise ValueError(f"Cannot compute P/E: EPS={eps} (cannot be 0)")

    return round(price / eps, decimals)


@register_calculator
def debt_to_equity(total_debt: float, total_equity: float, decimals: int = 2) -> float:
    validate_numeric(total_debt, total_equity, names=['total_debt', 'total_equity'])
    validate_positive(total_debt, 'total_debt')
    validate_positive(total_equity, 'total_equity')

    if total_equity == 0:
        raise ValueError(f"Cannot compute debt-to-equity: total_equity={total_equity} (cannot be 0)")

    return round(total_debt / total_equity, decimals)


@register_calculator
def operating_margin(operating_income: float, revenue: float, as_percent: bool = True, decimals: int = 2) -> float:
    validate_numeric(operating_income, revenue, names=['operating_income', 'revenue'])

    if revenue == 0:
        raise ValueError(f"Cannot compute operating margin: revenue={revenue} (cannot be 0)")

    result = operating_income / revenue
    if as_percent:
        result *= 100
    return round(result, decimals)


@register_calculator
def net_margin(net_income: float, revenue: float, as_percent: bool = True, decimals: int = 2) -> float:
    validate_numeric(net_income, revenue, names=['net_income', 'revenue'])

    if revenue == 0:
        raise ValueError(f"Cannot compute net margin: revenue={revenue} (cannot be 0)")

    result = net_income / revenue
    if as_percent:
        result *= 100
    return round(result, decimals)


@register_calculator
def return_on_equity(net_income: float, equity: float, as_percent: bool = True, decimals: int = 2) -> float:
    validate_numeric(net_income, equity, names=['net_income', 'equity'])

    if equity == 0:
        raise ValueError(f"Cannot compute ROE: equity={equity} (cannot be 0)")

    result = net_income / equity
    if as_percent:
        result *= 100
    return round(result, decimals)


@register_calculator
def return_on_assets(net_income: float, assets: float, as_percent: bool = True, decimals: int = 2) -> float:
    validate_numeric(net_income, assets, names=['net_income', 'assets'])

    if assets == 0:
        raise ValueError(f"Cannot compute ROA: assets={assets} (cannot be 0)")

    result = net_income / assets
    if as_percent:
        result *= 100
    return round(result, decimals)


@register_calculator
def current_ratio(current_assets: float, current_liabilities: float, decimals: int = 2) -> float:
    validate_numeric(current_assets, current_liabilities, names=['current_assets', 'current_liabilities'])

    if current_liabilities == 0:
        raise ValueError(f"Cannot compute current ratio: current_liabilities={current_liabilities} (cannot be 0)")

    return round(current_assets / current_liabilities, decimals)


@register_calculator
def quick_ratio(current_assets: float, inventory: float, current_liabilities: float, decimals: int = 2) -> float:
    validate_numeric(current_assets, inventory, current_liabilities,
                    names=['current_assets', 'inventory', 'current_liabilities'])

    if current_liabilities == 0:
        raise ValueError(f"Cannot compute quick ratio: current_liabilities={current_liabilities} (cannot be 0)")

    return round((current_assets - inventory) / current_liabilities, decimals)


@register_calculator
def ebitda_margin(ebitda: float, revenue: float, as_percent: bool = True, decimals: int = 2) -> float:
    validate_numeric(ebitda, revenue, names=['ebitda', 'revenue'])

    if revenue == 0:
        raise ValueError(f"Cannot compute EBITDA margin: revenue={revenue} (cannot be 0)")

    result = ebitda / revenue
    if as_percent:
        result *= 100
    return round(result, decimals)


def get_available_calculators() -> Dict[str, Callable]:
    return CALCULATOR_FUNCTIONS.copy()


def calculate_ratios(data: Dict[str, float], decimals: int = 2) -> Dict[str, float]:

    results = {}

    revenue = data.get('revenue')
    net_income = data.get('net_income')
    operating_income = data.get('operating_income')
    ebitda = data.get('ebitda')
    equity = data.get('equity')
    assets = data.get('assets')
    total_debt = data.get('total_debt')
    current_assets = data.get('current_assets')
    current_liabilities = data.get('current_liabilities')
    inventory = data.get('inventory')

    if revenue and net_income:
        try:
            results['net_margin'] = net_margin(net_income, revenue, decimals=decimals)
        except ValueError:
            pass

    if revenue and operating_income:
        try:
            results['operating_margin'] = operating_margin(operating_income, revenue, decimals=decimals)
        except ValueError:
            pass

    if revenue and ebitda:
        try:
            results['ebitda_margin'] = ebitda_margin(ebitda, revenue, decimals=decimals)
        except ValueError:
            pass

    if net_income and equity:
        try:
            results['roe'] = return_on_equity(net_income, equity, decimals=decimals)
        except ValueError:
            pass

    if net_income and assets:
        try:
            results['roa'] = return_on_assets(net_income, assets, decimals=decimals)
        except ValueError:
            pass

    if total_debt and equity:
        try:
            results['debt_to_equity'] = debt_to_equity(total_debt, equity, decimals=decimals)
        except ValueError:
            pass

    if current_assets and current_liabilities:
        try:
            results['current_ratio'] = current_ratio(current_assets, current_liabilities, decimals=decimals)
        except ValueError:
            pass

    if current_assets and inventory and current_liabilities:
        try:
            results['quick_ratio'] = quick_ratio(current_assets, inventory, current_liabilities, decimals=decimals)
        except ValueError:
            pass

    return results
