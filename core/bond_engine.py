"""Quantitative fixed-income bond pricing, yield, and duration/convexity engine.

All calculations use explicit numpy vectorization and analytical Newton-Raphson
with a guaranteed-convergence bisection fallback (no opaque black-box libraries).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from core.day_count import (
    accrued_period_metrics,
    days_30_360_us,
    is_end_of_month,
    shift_months,
    year_fraction,
)
from core.models import (
    AccruedPeriodInfo,
    BondAnalysisResult,
    BondMetrics,
    BondSpec,
    CashFlowRow,
    DayCountConvention,
    QuoteStatus,
)

ZERO_COUPON_COMPOUNDING_FREQ: int = 2  # Standard institutional Bond-Equivalent Yield (BEY)


@dataclass(frozen=True)
class _ScheduleContext:
    """Internal raw cash-flow schedule before discounting."""

    prev_coupon_date: date | None
    next_coupon_date: date
    future_dates: list[date]
    period_days_list: list[int]
    coupons: np.ndarray
    principals: np.ndarray
    cash_flows: np.ndarray
    n_periods: np.ndarray
    t_years: np.ndarray
    compounding_freq: int
    accrued_info: AccruedPeriodInfo | None
    accrued_interest_currency: float
    years_to_maturity: float


def _period_days_for_convention(
    start: date,
    end: date,
    convention: DayCountConvention,
) -> int:
    if convention == DayCountConvention.THIRTY_360:
        return days_30_360_us(start, end)
    return (end - start).days


def _build_schedule(spec: BondSpec, include_period_days: bool = True) -> _ScheduleContext:
    """Build exact cash-flow dates backward from maturity_date and compute accrued interest."""
    settlement = spec.settlement_date
    maturity = spec.maturity_date

    # Zero-coupon bond: single principal cash flow at maturity, semi-annual BEY compounding
    if spec.frequency == 0:
        m = ZERO_COUPON_COMPOUNDING_FREQ
        ytm_years = year_fraction(settlement, maturity, spec.day_count_convention)
        if ytm_years <= 0.0:
            raise ValueError("Time to maturity must be strictly positive.")
        n_periods = np.array([m * ytm_years], dtype=np.float64)
        t_years = np.array([ytm_years], dtype=np.float64)
        coupons = np.array([0.0], dtype=np.float64)
        principals = np.array([spec.face_value], dtype=np.float64)
        cash_flows = principals.copy()
        period_days = _period_days_for_convention(settlement, maturity, spec.day_count_convention)
        return _ScheduleContext(
            prev_coupon_date=None,
            next_coupon_date=maturity,
            future_dates=[maturity],
            period_days_list=[period_days],
            coupons=coupons,
            principals=principals,
            cash_flows=cash_flows,
            n_periods=n_periods,
            t_years=t_years,
            compounding_freq=m,
            accrued_info=None,
            accrued_interest_currency=0.0,
            years_to_maturity=ytm_years,
        )

    # Regular coupon-paying bond: generate schedule backward from maturity_date
    freq = spec.frequency
    months_step = 12 // freq
    preserve_eom = is_end_of_month(maturity)

    backward_dates: list[date] = []
    step = 0
    while True:
        d = shift_months(maturity, -step * months_step, preserve_eom=preserve_eom)
        if d <= settlement:
            prev_coupon_date = d
            break
        backward_dates.append(d)
        step += 1

    future_dates = list(reversed(backward_dates))
    next_coupon_date = future_dates[0]

    accrued_info = accrued_period_metrics(
        prev_coupon=prev_coupon_date,
        settlement=settlement,
        next_coupon=next_coupon_date,
        frequency=freq,
        convention=spec.day_count_convention,
    )

    accrued_interest = (
        spec.face_value * spec.coupon_rate_decimal * accrued_info.accrual_year_fraction
    )

    n_flows = len(future_dates)
    coupon_amount = spec.face_value * spec.coupon_rate_decimal / freq

    coupons = np.full(n_flows, coupon_amount, dtype=np.float64)
    principals = np.zeros(n_flows, dtype=np.float64)
    principals[-1] = spec.face_value
    cash_flows = coupons + principals

    indices = np.arange(n_flows, dtype=np.float64)
    n_periods = accrued_info.remaining_period_fraction + indices
    t_years = n_periods / float(freq)

    period_days_list: list[int] = []
    if include_period_days:
        for idx, pay_date in enumerate(future_dates):
            period_start = prev_coupon_date if idx == 0 else future_dates[idx - 1]
            period_days_list.append(
                _period_days_for_convention(period_start, pay_date, spec.day_count_convention)
            )

    return _ScheduleContext(
        prev_coupon_date=prev_coupon_date,
        next_coupon_date=next_coupon_date,
        future_dates=future_dates,
        period_days_list=period_days_list,
        coupons=coupons,
        principals=principals,
        cash_flows=cash_flows,
        n_periods=n_periods,
        t_years=t_years,
        compounding_freq=freq,
        accrued_info=accrued_info,
        accrued_interest_currency=float(accrued_interest),
        years_to_maturity=float(t_years[-1]),
    )


def price_from_yield(
    cash_flows: np.ndarray,
    n_periods: np.ndarray,
    annual_yield: float,
    compounding_freq: int,
) -> float:
    """Calculate exact present value (dirty price) given annualized yield (decimal)."""
    base = 1.0 + annual_yield / compounding_freq
    if base <= 0.0:
        raise ValueError(
            f"Yield ({annual_yield:.6f}) is at or below compounding singularity (-{compounding_freq})."
        )
    discount_factors = np.power(base, -n_periods)
    return float(np.dot(cash_flows, discount_factors))


def solve_yield_brentq(
    cash_flows: np.ndarray,
    n_periods: np.ndarray,
    target_dirty_price: float,
    compounding_freq: int,
    initial_guess: float = 0.04,
) -> float:
    """Solve annualized yield (decimal) equating PV(cash_flows) to target_dirty_price.

    Uses analytical Newton-Raphson (typically 3-4 iterations to 1e-12 accuracy) with
    a guaranteed-convergence pure-Python bisection fallback.
    """
    if target_dirty_price <= 0.0:
        raise ValueError("Target dirty price must be strictly positive.")

    # Fast path: analytical Newton-Raphson
    m = float(compounding_freq)
    y = initial_guess if (1.0 + initial_guess / m) > 1e-4 else 0.04
    for _ in range(12):
        base = 1.0 + y / m
        if base <= 1e-6:
            break
        dfs = np.power(base, -n_periods)
        pv = float(np.dot(cash_flows, dfs))
        diff = pv - target_dirty_price
        if abs(diff) <= 1e-12 * max(1.0, target_dirty_price):
            return float(y)
        # d(PV)/dy = -sum(n_k * CF_k * base^(-n_k - 1)) / m
        dpv_dy = -float(np.dot(cash_flows * n_periods, dfs)) / (m * base)
        if dpv_dy >= 0.0 or abs(dpv_dy) < 1e-18:
            break
        step = diff / dpv_dy
        y_next = y - step
        if abs(step) <= 1e-12:
            if abs(price_from_yield(cash_flows, n_periods, y_next, compounding_freq) - target_dirty_price) <= 1e-9:
                return float(y_next)
        if 1.0 + y_next / m <= 1e-6 or abs(y_next) > 50.0:
            break
        y = y_next

    # Guaranteed fallback: bracketed bisection (PV is strictly decreasing in yield)
    def objective(val: float) -> float:
        return price_from_yield(cash_flows, n_periods, val, compounding_freq) - target_dirty_price

    low = -m + 1e-4
    while objective(low) <= 0.0:
        gap = low + m
        if gap < 1e-12:
            raise ValueError(
                "Could not bracket yield solution on the lower bound; check input price."
            )
        low = -m + gap * 0.1

    high = 0.50
    while objective(high) > 0.0:
        high *= 2.0
        if high > 1000.0:
            raise ValueError(
                "Could not bracket yield solution on the upper bound (>100,000% yield)."
            )

    price_tol = 1e-12 * max(1.0, target_dirty_price)
    for _ in range(100):
        mid = 0.5 * (low + high)
        f_mid = objective(mid)
        if abs(f_mid) <= price_tol or (high - low) <= 1e-12 * max(1.0, abs(mid)):
            return float(mid)
        if f_mid > 0.0:
            low = mid
        else:
            high = mid

    return float(0.5 * (low + high))


def _classify_quote_status(clean_price_pct: float, tol: float = 1e-6) -> QuoteStatus:
    if abs(clean_price_pct - 100.0) <= tol:
        return QuoteStatus.PAR
    if clean_price_pct < 100.0:
        return QuoteStatus.DISCOUNT
    return QuoteStatus.PREMIUM


def analyze_bond(spec: BondSpec, include_cash_flows: bool = True) -> BondAnalysisResult:
    """Run mathematical valuation, yield, and duration/convexity analysis for a bond."""
    schedule = _build_schedule(spec, include_period_days=include_cash_flows)

    clean_curr = spec.clean_price_currency
    clean_pct = spec.clean_price_pct
    accrued_curr = schedule.accrued_interest_currency
    accrued_pct = spec.to_percent_of_par(accrued_curr)
    dirty_curr = clean_curr + accrued_curr
    dirty_pct = spec.to_percent_of_par(dirty_curr)
    quote_status = _classify_quote_status(clean_pct)

    m = schedule.compounding_freq
    # Simple yield approximation as a warm start for Newton-Raphson
    approx_guess = (
        spec.coupon_rate_decimal + (1.0 - clean_pct / 100.0) / max(schedule.years_to_maturity, 0.25)
    ) / max(0.5 * (1.0 + clean_pct / 100.0), 0.1)
    ytm_annual = solve_yield_brentq(
        schedule.cash_flows, schedule.n_periods, dirty_curr, m, initial_guess=approx_guess
    )
    ytm_annual_pct = ytm_annual * 100.0
    ytm_periodic_pct = (ytm_annual / m) * 100.0

    annual_coupon = spec.face_value * spec.coupon_rate_decimal
    current_yield_pct = (annual_coupon / clean_curr) * 100.0 if spec.frequency > 0 else 0.0

    base = 1.0 + ytm_annual / m
    discount_factors = np.power(base, -schedule.n_periods)
    present_values = schedule.cash_flows * discount_factors
    total_pv = float(np.sum(present_values))

    cash_flow_rows: list[CashFlowRow] = []
    if include_cash_flows:
        inv_pv_pct = 100.0 / total_pv
        for idx in range(len(schedule.future_dates)):
            pv_val = float(present_values[idx])
            cash_flow_rows.append(
                CashFlowRow(
                    period_index=idx + 1,
                    payment_date=schedule.future_dates[idx],
                    period_days=schedule.period_days_list[idx],
                    time_in_periods=float(schedule.n_periods[idx]),
                    time_in_years=float(schedule.t_years[idx]),
                    coupon=float(schedule.coupons[idx]),
                    principal=float(schedule.principals[idx]),
                    total_cash_flow=float(schedule.cash_flows[idx]),
                    discount_factor=float(discount_factors[idx]),
                    present_value=pv_val,
                    pv_weight_pct=pv_val * inv_pv_pct,
                )
            )

    macaulay_duration = float(np.dot(schedule.t_years, present_values) / total_pv)
    modified_duration = macaulay_duration / base
    convexity = float(
        np.dot(schedule.t_years * (schedule.t_years + 1.0 / m), present_values)
        / (total_pv * (base**2))
    )
    dv01_currency = dirty_curr * modified_duration * 1e-4
    dv01_pct_of_par = spec.to_percent_of_par(dv01_currency)
    price_change_plus_1bp = (
        price_from_yield(schedule.cash_flows, schedule.n_periods, ytm_annual + 1e-4, m) - dirty_curr
        if include_cash_flows
        else -dv01_currency
    )

    accrued_days = schedule.accrued_info.accrued_days if schedule.accrued_info else 0
    period_days = (
        schedule.accrued_info.period_days
        if schedule.accrued_info
        else (schedule.period_days_list[0] if schedule.period_days_list else 0)
    )
    period_fraction_elapsed = (
        schedule.accrued_info.period_fraction_elapsed if schedule.accrued_info else 0.0
    )

    metrics = BondMetrics(
        prev_coupon_date=schedule.prev_coupon_date,
        next_coupon_date=schedule.next_coupon_date,
        compounding_frequency=m,
        accrued_days=accrued_days,
        period_days=period_days,
        period_fraction_elapsed=period_fraction_elapsed,
        years_to_maturity=schedule.years_to_maturity,
        clean_price_currency=clean_curr,
        clean_price_pct=clean_pct,
        accrued_interest_currency=accrued_curr,
        accrued_interest_pct=accrued_pct,
        dirty_price_currency=dirty_curr,
        dirty_price_pct=dirty_pct,
        quote_status=quote_status,
        current_yield_pct=current_yield_pct,
        ytm_annual_pct=ytm_annual_pct,
        ytm_periodic_pct=ytm_periodic_pct,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        convexity=convexity,
        dv01_currency=dv01_currency,
        dv01_pct_of_par=dv01_pct_of_par,
        price_change_plus_1bp=price_change_plus_1bp,
    )

    return BondAnalysisResult(
        spec=spec,
        metrics=metrics,
        cash_flows=cash_flow_rows,
    )
