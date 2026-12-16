"""Quantitative universe analytics for comparing French OATs available on DEGIRO."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from core.bond_engine import analyze_oat
from core.market_data import MarketQuote
from core.models import BondMetrics
from core.oat_catalog import OatCatalogEntry

CurveFit = tuple[Optional[tuple[float, ...]], Optional[float], Optional[float]]


@dataclass(frozen=True)
class OatSnapshot:
    """Combined static metadata, Euronext Paris quote/liquidity, and bond metrics."""

    entry: OatCatalogEntry
    quote: MarketQuote
    metrics: Optional[BondMetrics]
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
    return np.poly1d(np.polyfit(durations, yields, deg=deg))


def evaluate_curve_from_coeffs(
    curve_fit: CurveFit,
    x_min: float,
    x_max: float,
    num_points: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a pre-fitted polynomial curve over `[x_min, x_max]` clipped to its fitted domain."""
    coeffs, domain_min, domain_max = curve_fit
    if not coeffs or domain_min is None or domain_max is None:
        return np.array([]), np.array([])
    lo = max(domain_min, x_min)
    hi = min(domain_max, x_max)
    if hi <= lo:
        return np.array([]), np.array([])
    x_grid = np.linspace(lo, hi, num_points)
    return x_grid, np.polyval(coeffs, x_grid)


def analyze_oat_universe(
    entries: Iterable[OatCatalogEntry],
    quotes: dict[str, MarketQuote],
    settlement_date: date,
    face_value: float = 1000.0,
) -> tuple[list[OatSnapshot], CurveFit]:
    """Analyze every OAT in the catalog and fit the nominal YTM vs. Duration curve once."""
    raw_items: list[tuple[OatCatalogEntry, MarketQuote, Optional[BondMetrics]]] = []

    for entry in entries:
        quote = quotes.get(entry.ticker)
        if quote is None:
            continue

        metrics: Optional[BondMetrics] = None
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
                metrics = analyze_oat(spec)
            except Exception:
                metrics = None

        raw_items.append((entry, quote, metrics))

    durs = np.array(
        [m.modified_duration for _, _, m in raw_items if m is not None], dtype=np.float64
    )
    ytms = np.array(
        [m.ytm_annual_pct for _, _, m in raw_items if m is not None], dtype=np.float64
    )
    poly = _fit_nominal_poly(durs, ytms)

    if poly is not None:
        curve_fit: CurveFit = (
            tuple(float(c) for c in poly.coeffs),
            float(np.min(durs)),
            float(np.max(durs)),
        )
    else:
        curve_fit = (None, None, None)

    snapshots: list[OatSnapshot] = []
    for entry, quote, metrics in raw_items:
        curve_spread_bps: Optional[float] = None
        if metrics is not None and poly is not None:
            expected_ytm = float(poly(metrics.modified_duration))
            curve_spread_bps = (metrics.ytm_annual_pct - expected_ytm) * 100.0

        snapshots.append(
            OatSnapshot(
                entry=entry,
                quote=quote,
                metrics=metrics,
                curve_spread_bps=curve_spread_bps,
            )
        )

    return snapshots, curve_fit


def snapshots_to_dataframe(snapshots: Iterable[OatSnapshot]) -> pd.DataFrame:
    """Convert analyzed OAT snapshots to a DataFrame for display and CSV export."""
    rows: list[dict] = []
    for s in snapshots:
        e = s.entry
        q = s.quote
        m = s.metrics
        rows.append(
            {
                "Emisión": e.name,
                "Ticker": e.ticker,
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
            }
        )
    return pd.DataFrame(rows)
