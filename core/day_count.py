"""Institutional day-count conventions and schedule date utilities.

Implements:
- ACT/ACT (ICMA for regular coupon periods, ISDA for zero-coupon / arbitrary intervals)
- 30/360 (US / NASD bond basis)
- ACT/365 (Fixed)
"""

from __future__ import annotations

import calendar
from datetime import date

from dateutil.relativedelta import relativedelta

from core.models import AccruedPeriodInfo, DayCountConvention


def is_leap_year(year: int) -> bool:
    """Return True if the given calendar year is a leap year."""
    return calendar.isleap(year)


def last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day of the given year and month."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if date `d` is the last calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def shift_months(base_date: date, months: int, preserve_eom: bool = True) -> date:
    """Shift `base_date` by `months` (positive or negative), preserving EOM if requested."""
    shifted = base_date + relativedelta(months=months)
    if preserve_eom and is_end_of_month(base_date):
        return date(shifted.year, shifted.month, last_day_of_month(shifted.year, shifted.month))
    return shifted


def _is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and d.day == last_day_of_month(d.year, 2)


def days_30_360_us(start: date, end: date) -> int:
    """Compute day count between `start` and `end` under 30U/360 (US / NASD) convention."""
    if end < start:
        return -days_30_360_us(end, start)

    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    # US / NASD (SIA) February end-of-month adjustment
    if _is_last_day_of_february(start) and _is_last_day_of_february(end):
        d2 = 30
    if _is_last_day_of_february(start):
        d1 = 30

    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def year_fraction_act_act_isda(start: date, end: date) -> float:
    """Compute exact ACT/ACT (ISDA) year fraction, splitting across leap and non-leap years."""
    if end == start:
        return 0.0
    if end < start:
        return -year_fraction_act_act_isda(end, start)

    if start.year == end.year:
        denom = 366.0 if is_leap_year(start.year) else 365.0
        return (end - start).days / denom

    # First partial year
    first_year_end = date(start.year + 1, 1, 1)
    first_denom = 366.0 if is_leap_year(start.year) else 365.0
    total = (first_year_end - start).days / first_denom

    # Full intermediate years
    total += float(end.year - start.year - 1)

    # Final partial year
    last_year_start = date(end.year, 1, 1)
    last_denom = 366.0 if is_leap_year(end.year) else 365.0
    total += (end - last_year_start).days / last_denom

    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
) -> float:
    """Compute year fraction between two arbitrary dates under `convention`."""
    if end == start:
        return 0.0
    if convention == DayCountConvention.ACT_ACT:
        return year_fraction_act_act_isda(start, end)
    if convention == DayCountConvention.THIRTY_360:
        return days_30_360_us(start, end) / 360.0
    if convention == DayCountConvention.ACT_365:
        return (end - start).days / 365.0
    raise ValueError(f"Unsupported day count convention: {convention}")


def accrued_period_metrics(
    prev_coupon: date,
    settlement: date,
    next_coupon: date,
    frequency: int,
    convention: DayCountConvention,
) -> AccruedPeriodInfo:
    """Compute day counts, accrual year fraction, and period fractions for a coupon period.

    Assumes `prev_coupon <= settlement < next_coupon` and `frequency in (1, 2, 4)`.
    """
    if not (prev_coupon <= settlement < next_coupon):
        raise ValueError(
            f"Expected prev_coupon ({prev_coupon}) <= settlement ({settlement}) "
            f"< next_coupon ({next_coupon})."
        )
    if frequency not in (1, 2, 4):
        raise ValueError(f"Coupon frequency must be 1, 2, or 4; got {frequency}.")

    actual_accrued = (settlement - prev_coupon).days
    actual_period = (next_coupon - prev_coupon).days

    if convention == DayCountConvention.ACT_ACT:
        # ICMA Bond Basis: exact fraction of the actual coupon period
        period_frac = actual_accrued / actual_period
        accrual_yf = period_frac / frequency
        remaining_frac = (next_coupon - settlement).days / actual_period
        return AccruedPeriodInfo(
            accrued_days=actual_accrued,
            period_days=actual_period,
            actual_accrued_days=actual_accrued,
            actual_period_days=actual_period,
            accrual_year_fraction=accrual_yf,
            period_fraction_elapsed=period_frac,
            remaining_period_fraction=remaining_frac,
        )

    if convention == DayCountConvention.THIRTY_360:
        d_accrued = days_30_360_us(prev_coupon, settlement)
        d_period = 360 // frequency
        accrual_yf = d_accrued / 360.0
        period_frac = d_accrued / d_period
        # Clamp strictly > 0 for the edge case where 30/360 maps day 31 to 30 at period boundary
        remaining_frac = max(1e-9, (d_period - d_accrued) / d_period)
        return AccruedPeriodInfo(
            accrued_days=d_accrued,
            period_days=d_period,
            actual_accrued_days=actual_accrued,
            actual_period_days=actual_period,
            accrual_year_fraction=accrual_yf,
            period_fraction_elapsed=period_frac,
            remaining_period_fraction=remaining_frac,
        )

    if convention == DayCountConvention.ACT_365:
        accrual_yf = actual_accrued / 365.0
        period_frac = accrual_yf * frequency
        # Discounting period remaining uses actual period ratio so w stays strictly in (0, 1]
        # and equals 1.0 identically on coupon dates.
        remaining_frac = (next_coupon - settlement).days / actual_period
        return AccruedPeriodInfo(
            accrued_days=actual_accrued,
            period_days=actual_period,
            actual_accrued_days=actual_accrued,
            actual_period_days=actual_period,
            accrual_year_fraction=accrual_yf,
            period_fraction_elapsed=period_frac,
            remaining_period_fraction=remaining_frac,
        )

    raise ValueError(f"Unsupported day count convention: {convention}")
