"""Quantitative fixed-income engine for French OATs (Annual coupons, ACT/ACT ICMA).

Uses vectorized NumPy discounting and analytical Newton-Raphson with a
guaranteed-convergence bisection fallback.
"""

from __future__ import annotations

import calendar
from datetime import date

import numpy as np

from core.models import BondMetrics, BondSpec


def _shift_years(base_date: date, years: int, preserve_eom: bool = True) -> date:
    """Shift `base_date` by an integer number of years, preserving end-of-month if requested."""
    target_year = base_date.year + years
    last_dom = calendar.monthrange(target_year, base_date.month)[1]
    if preserve_eom and base_date.day == calendar.monthrange(base_date.year, base_date.month)[1]:
        return date(target_year, base_date.month, last_dom)
    return date(target_year, base_date.month, min(base_date.day, last_dom))


def price_from_yield(
    cash_flows: np.ndarray,
    t_years: np.ndarray,
    annual_yield: float,
) -> float:
    """Calculate exact present value (dirty price) given annual yield (decimal)."""
    base = 1.0 + annual_yield
    if base <= 0.0:
        raise ValueError(f"Yield ({annual_yield:.6f}) is at or below -100%.")
    return float(np.dot(cash_flows, np.power(base, -t_years)))


def solve_ytm(
    cash_flows: np.ndarray,
    t_years: np.ndarray,
    target_dirty_price: float,
    initial_guess: float = 0.04,
) -> float:
    """Solve annual yield (decimal) equating PV(cash_flows) to `target_dirty_price`."""
    if target_dirty_price <= 0.0:
        raise ValueError("Target dirty price must be strictly positive.")

    # Fast path: analytical Newton-Raphson (3-4 iterations to 1e-12)
    y = initial_guess if (1.0 + initial_guess) > 1e-4 else 0.04
    tol = 1e-12 * max(1.0, target_dirty_price)
    for _ in range(12):
        base = 1.0 + y
        if base <= 1e-6:
            break
        dfs = np.power(base, -t_years)
        diff = float(np.dot(cash_flows, dfs)) - target_dirty_price
        if abs(diff) <= tol:
            return float(y)
        dpv_dy = -float(np.dot(cash_flows * t_years, dfs)) / base
        if dpv_dy >= 0.0 or abs(dpv_dy) < 1e-18:
            break
        step = diff / dpv_dy
        y_next = y - step
        if abs(step) <= 1e-12 and abs(price_from_yield(cash_flows, t_years, y_next) - target_dirty_price) <= 1e-9:
            return float(y_next)
        if 1.0 + y_next <= 1e-6 or abs(y_next) > 50.0:
            break
        y = y_next

    # Guaranteed fallback: bracketed bisection (PV is strictly decreasing in yield)
    def objective(val: float) -> float:
        return price_from_yield(cash_flows, t_years, val) - target_dirty_price

    low = -0.9999
    while objective(low) <= 0.0:
        gap = low + 1.0
        if gap < 1e-12:
            raise ValueError("Could not bracket yield solution on the lower bound; check input price.")
        low = -1.0 + gap * 0.1

    high = 0.50
    while objective(high) > 0.0:
        high *= 2.0
        if high > 1000.0:
            raise ValueError("Could not bracket yield solution on the upper bound.")

    for _ in range(100):
        mid = 0.5 * (low + high)
        f_mid = objective(mid)
        if abs(f_mid) <= tol or (high - low) <= 1e-12 * max(1.0, abs(mid)):
            return float(mid)
        if f_mid > 0.0:
            low = mid
        else:
            high = mid

    return float(0.5 * (low + high))


def analyze_oat(spec: BondSpec) -> BondMetrics:
    """Compute ACT/ACT ICMA accrued interest, YTM, duration, and convexity for a French OAT."""
    settlement = spec.settlement_date
    maturity = spec.maturity_date
    preserve_eom = maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]

    # Count future annual coupon dates backward from maturity_date
    n_flows = 0
    next_coupon_date = maturity
    while True:
        d = _shift_years(maturity, -n_flows, preserve_eom=preserve_eom)
        if d <= settlement:
            prev_coupon_date = d
            break
        next_coupon_date = d
        n_flows += 1

    actual_period = (next_coupon_date - prev_coupon_date).days
    actual_accrued = (settlement - prev_coupon_date).days
    period_frac = actual_accrued / actual_period
    remaining_frac = (next_coupon_date - settlement).days / actual_period

    accrued_pct = spec.coupon_rate * period_frac
    dirty_pct = spec.clean_price + accrued_pct
    dirty_curr = spec.face_value * (dirty_pct / 100.0)

    coupon_curr = spec.face_value * spec.coupon_rate_decimal
    cash_flows = np.full(n_flows, coupon_curr, dtype=np.float64)
    cash_flows[-1] += spec.face_value
    t_years = remaining_frac + np.arange(n_flows, dtype=np.float64)
    years_to_maturity = float(t_years[-1])

    approx_guess = (
        spec.coupon_rate_decimal + (1.0 - spec.clean_price / 100.0) / max(years_to_maturity, 0.25)
    ) / max(0.5 * (1.0 + spec.clean_price / 100.0), 0.1)

    ytm_annual = solve_ytm(cash_flows, t_years, dirty_curr, initial_guess=approx_guess)
    base = 1.0 + ytm_annual
    present_values = cash_flows * np.power(base, -t_years)
    total_pv = float(np.sum(present_values))

    macaulay_duration = float(np.dot(t_years, present_values) / total_pv)
    modified_duration = macaulay_duration / base
    convexity = float(
        np.dot(t_years * (t_years + 1.0), present_values) / (total_pv * (base**2))
    )

    return BondMetrics(
        prev_coupon_date=prev_coupon_date,
        next_coupon_date=next_coupon_date,
        years_to_maturity=years_to_maturity,
        clean_price_pct=spec.clean_price,
        accrued_interest_pct=accrued_pct,
        dirty_price_pct=dirty_pct,
        ytm_annual_pct=ytm_annual * 100.0,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        convexity=convexity,
    )
