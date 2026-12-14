"""Core quantitative bond and OAT universe analysis engine."""

from core.bond_engine import (
    analyze_bond,
    price_from_yield,
    solve_yield_brentq,
)
from core.market_data import (
    MarketQuote,
    business_days_since_trade,
    classify_liquidity,
    classify_price_freshness,
    fetch_euronext_oat_quotes,
)
from core.models import (
    AccruedPeriodInfo,
    BondAnalysisResult,
    BondMetrics,
    BondSpec,
    CashFlowRow,
    DayCountConvention,
    PriceInputMode,
    QuoteStatus,
)
from core.oat_analyzer import (
    OatSnapshot,
    analyze_oat_universe,
    fit_ytm_vs_duration_curve,
    snapshots_to_dataframe,
)
from core.oat_catalog import (
    OatCatalogEntry,
    default_euronext_settlement_date,
    load_oat_catalog,
)

__all__ = [
    "AccruedPeriodInfo",
    "BondAnalysisResult",
    "BondMetrics",
    "BondSpec",
    "CashFlowRow",
    "DayCountConvention",
    "MarketQuote",
    "OatCatalogEntry",
    "OatSnapshot",
    "PriceInputMode",
    "QuoteStatus",
    "analyze_bond",
    "analyze_oat_universe",
    "business_days_since_trade",
    "classify_liquidity",
    "classify_price_freshness",
    "default_euronext_settlement_date",
    "fetch_euronext_oat_quotes",
    "fit_ytm_vs_duration_curve",
    "load_oat_catalog",
    "price_from_yield",
    "snapshots_to_dataframe",
    "solve_yield_brentq",
]
