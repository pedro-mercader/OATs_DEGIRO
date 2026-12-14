"""Quantitative universe analytics for comparing French OATs available on DEGIRO."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from core.bond_engine import analyze_bond
from core.market_data import MarketQuote
from core.models import BondAnalysisResult
from core.oat_catalog import OatCatalogEntry


@dataclass(frozen=True)
class OatSnapshot:
    """Combined static metadata, Euronext Paris quote/liquidity, and bond analytics."""

    entry: OatCatalogEntry
    quote: MarketQuote
    analysis: Optional[BondAnalysisResult]
    curve_spread_bps: Optional[float]


def _fit_nominal_poly(
    durations: np.ndarray,
    yields: np.ndarray,
) -> Optional[np.poly1d]:
    """Fit a smooth low-degree polynomial of YTM (%) vs Modified Duration."""
    n = len(durations)
    if n < 3:
        return None
    deg = 3 if n >= 7 else 2
    coeffs = np.polyfit(durations, yields, deg=deg)
    return np.poly1d(coeffs)


def fit_curve_coeffs(
    snapshots: Iterable[OatSnapshot],
) -> tuple[Optional[tuple[float, ...]], Optional[float], Optional[float]]:
    """Precompute polynomial coefficients and valid duration bounds across nominal OATs."""
    nominal = [
        s for s in snapshots if s.analysis is not None and not s.entry.is_inflation_linked
    ]
    if len(nominal) < 3:
        return None, None, None
    durs = np.array([s.analysis.metrics.modified_duration for s in nominal], dtype=np.float64)
    ytms = np.array([s.analysis.metrics.ytm_annual_pct for s in nominal], dtype=np.float64)
    poly = _fit_nominal_poly(durs, ytms)
    if poly is None:
        return None, None, None
    return tuple(float(c) for c in poly.coeffs), float(np.min(durs)), float(np.max(durs))


def evaluate_curve_from_coeffs(
    coeffs: Optional[tuple[float, ...]],
    domain_min: Optional[float],
    domain_max: Optional[float],
    x_min: float,
    x_max: float,
    num_points: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a pre-fitted polynomial curve over `[x_min, x_max]` clipped to its fitted domain."""
    if not coeffs or domain_min is None or domain_max is None:
        return np.array([]), np.array([])
    lo = max(domain_min, x_min)
    hi = min(domain_max, x_max)
    if hi <= lo:
        return np.array([]), np.array([])
    x_grid = np.linspace(lo, hi, num_points)
    y_grid = np.polyval(coeffs, x_grid)
    return x_grid, y_grid


def fit_ytm_vs_duration_curve(
    snapshots: Iterable[OatSnapshot],
    num_points: int = 80,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return smooth (x_mod_duration, y_ytm_pct) arrays fitted across nominal OATs."""
    nominal = [
        s for s in snapshots if s.analysis is not None and not s.entry.is_inflation_linked
    ]
    if len(nominal) < 3:
        return np.array([]), np.array([])

    durs = np.array([s.analysis.metrics.modified_duration for s in nominal], dtype=np.float64)
    ytms = np.array([s.analysis.metrics.ytm_annual_pct for s in nominal], dtype=np.float64)
    poly = _fit_nominal_poly(durs, ytms)
    if poly is None:
        return np.array([]), np.array([])

    lo = float(np.min(durs)) if x_min is None else max(float(np.min(durs)), float(x_min))
    hi = float(np.max(durs)) if x_max is None else min(float(np.max(durs)), float(x_max))
    if hi <= lo:
        return np.array([]), np.array([])

    x_grid = np.linspace(lo, hi, num_points)
    y_grid = poly(x_grid)
    return x_grid, y_grid


def analyze_oat_universe(
    entries: Iterable[OatCatalogEntry],
    quotes: dict[str, MarketQuote],
    settlement_date: date,
    face_value: float = 1000.0,
) -> list[OatSnapshot]:
    """Analyze every OAT in the DEGIRO catalog using live/reference clean prices."""
    raw_items: list[tuple[OatCatalogEntry, MarketQuote, Optional[BondAnalysisResult]]] = []

    for entry in entries:
        quote = quotes.get(entry.ticker)
        if quote is None:
            continue

        analysis: Optional[BondAnalysisResult] = None
        if (
            quote.clean_price is not None
            and quote.clean_price > 0
            and entry.maturity_date > settlement_date
        ):
            try:
                spec = entry.to_bond_spec(
                    clean_price=quote.clean_price,
                    settlement_date=settlement_date,
                    face_value=face_value,
                )
                analysis = analyze_bond(spec, include_cash_flows=False)
            except Exception:
                analysis = None

        raw_items.append((entry, quote, analysis))

    nom_durs: list[float] = []
    nom_ytms: list[float] = []
    for entry, _, analysis in raw_items:
        if analysis is not None and not entry.is_inflation_linked:
            nom_durs.append(analysis.metrics.modified_duration)
            nom_ytms.append(analysis.metrics.ytm_annual_pct)

    poly = _fit_nominal_poly(
        np.array(nom_durs, dtype=np.float64),
        np.array(nom_ytms, dtype=np.float64),
    )

    snapshots: list[OatSnapshot] = []
    for entry, quote, analysis in raw_items:
        curve_spread_bps: Optional[float] = None
        if analysis is not None and poly is not None and not entry.is_inflation_linked:
            m = analysis.metrics
            expected_ytm = float(poly(m.modified_duration))
            curve_spread_bps = (m.ytm_annual_pct - expected_ytm) * 100.0

        snapshots.append(
            OatSnapshot(
                entry=entry,
                quote=quote,
                analysis=analysis,
                curve_spread_bps=curve_spread_bps,
            )
        )

    return snapshots


def snapshots_to_dataframe(snapshots: Iterable[OatSnapshot]) -> pd.DataFrame:
    """Convert analyzed OAT snapshots to a structured DataFrame for display/export."""
    rows: list[dict] = []
    for s in snapshots:
        e = s.entry
        q = s.quote
        m = s.analysis.metrics if s.analysis is not None else None
        rows.append(
            {
                "Emisión": e.name,
                "Ticker": e.ticker,
                "Cupón (%)": e.coupon_rate,
                "Vencimiento": e.maturity_date.isoformat(),
                "Precio Limpio (%)": q.clean_price if q.clean_price is not None else np.nan,
                "Precio Sucio (%)": m.dirty_price_pct if m else np.nan,
                "YTM (%)": m.ytm_annual_pct if m else np.nan,
                "Duración Mod.": m.modified_duration if m else np.nan,
                "Convexidad": m.convexity if m else np.nan,
                "Vol. Medio 5d (€ nom.)": (
                    q.avg_volume_5d if q.avg_volume_5d is not None else np.nan
                ),
                "Sesiones 5d": (
                    f"{q.active_sessions_5d}/{q.sessions_5d_count}"
                    if q.active_sessions_5d is not None and q.sessions_5d_count
                    else "—"
                ),
                "Cruces 5d": q.trades_5d if q.trades_5d is not None else np.nan,
                "Horquilla (bps)": q.spread_bps if q.spread_bps is not None else np.nan,
                "Últ. Cruce": (
                    q.last_active_trade_date.isoformat()
                    if q.last_active_trade_date is not None
                    else (
                        ">30d sin cruce"
                        if q.sessions_5d_count is not None
                        else (q.market_time.strftime("%Y-%m-%d") if q.market_time else "—")
                    )
                ),
            }
        )
    return pd.DataFrame(rows)
