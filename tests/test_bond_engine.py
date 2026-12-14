"""Unit tests for the quantitative fixed-income bond engine."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from pydantic import ValidationError

from core.bond_engine import analyze_bond, price_from_yield
from core.day_count import days_30_360_us
from core.models import (
    BondSpec,
    DayCountConvention,
    PriceInputMode,
    QuoteStatus,
)


@pytest.mark.parametrize(
    "convention",
    [
        DayCountConvention.ACT_ACT,
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_365,
    ],
)
@pytest.mark.parametrize("frequency", [1, 2, 4])
def test_par_bond_on_coupon_date_ytm_equals_coupon_and_zero_accrued(
    convention: DayCountConvention,
    frequency: int,
) -> None:
    """On a coupon date at par (100%), Accrued Interest must be 0 and YTM == coupon_rate."""
    spec = BondSpec(
        name="Par Bond",
        face_value=1000.0,
        coupon_rate=5.0,
        frequency=frequency,
        settlement_date=date(2026, 5, 15),
        maturity_date=date(2031, 5, 15),
        clean_price=100.0,
        price_mode=PriceInputMode.PERCENT_OF_PAR,
        day_count_convention=convention,
    )
    res = analyze_bond(spec)
    m = res.metrics

    assert m.accrued_interest_currency == pytest.approx(0.0, abs=1e-12)
    assert m.accrued_days == 0
    assert m.dirty_price_currency == pytest.approx(1000.0, abs=1e-12)
    assert m.quote_status == QuoteStatus.PAR
    assert m.ytm_annual_pct == pytest.approx(5.0, abs=1e-9)
    assert m.ytm_periodic_pct == pytest.approx(5.0 / frequency, abs=1e-9)
    assert m.current_yield_pct == pytest.approx(5.0, abs=1e-9)
    assert m.prev_coupon_date == date(2026, 5, 15)
    assert len(res.cash_flows) == 5 * frequency

    pv_sum = sum(cf.present_value for cf in res.cash_flows)
    assert pv_sum == pytest.approx(m.dirty_price_currency, abs=1e-9)


def test_day_count_conventions_accrued_interest() -> None:
    """Verify exact accrued interest across ACT/ACT, 30/360, and ACT/365 between coupons."""
    common = dict(
        face_value=1000.0,
        coupon_rate=6.0,
        frequency=2,
        settlement_date=date(2026, 8, 15),
        maturity_date=date(2031, 11, 15),
        clean_price=99.0,
        price_mode=PriceInputMode.PERCENT_OF_PAR,
    )

    res_act_act = analyze_bond(BondSpec(**common, day_count_convention=DayCountConvention.ACT_ACT))
    res_30_360 = analyze_bond(BondSpec(**common, day_count_convention=DayCountConvention.THIRTY_360))
    res_act_365 = analyze_bond(BondSpec(**common, day_count_convention=DayCountConvention.ACT_365))

    assert res_act_act.metrics.accrued_interest_currency == pytest.approx(15.0, abs=1e-9)
    assert res_act_act.metrics.dirty_price_currency == pytest.approx(1005.0, abs=1e-9)

    assert days_30_360_us(date(2026, 5, 15), date(2026, 8, 15)) == 90
    assert res_30_360.metrics.accrued_interest_currency == pytest.approx(15.0, abs=1e-9)

    expected_act_365 = 1000.0 * 0.06 * (92.0 / 365.0)
    assert res_act_365.metrics.accrued_interest_currency == pytest.approx(expected_act_365, abs=1e-9)


def test_price_mode_percent_vs_currency_equivalence() -> None:
    """Pricing with 98.5% of par vs 985.0 currency on FV=1000 must produce identical metrics."""
    base = dict(
        face_value=1000.0,
        coupon_rate=4.25,
        frequency=2,
        settlement_date=date(2026, 8, 15),
        maturity_date=date(2036, 5, 15),
        day_count_convention=DayCountConvention.ACT_ACT,
    )
    res_pct = analyze_bond(
        BondSpec(**base, clean_price=98.50, price_mode=PriceInputMode.PERCENT_OF_PAR)
    )
    res_curr = analyze_bond(
        BondSpec(**base, clean_price=985.0, price_mode=PriceInputMode.CURRENCY)
    )

    assert res_pct.metrics.ytm_annual_pct == pytest.approx(res_curr.metrics.ytm_annual_pct, abs=1e-12)
    assert res_pct.metrics.dirty_price_currency == pytest.approx(
        res_curr.metrics.dirty_price_currency, abs=1e-12
    )
    assert res_pct.metrics.modified_duration == pytest.approx(
        res_curr.metrics.modified_duration, abs=1e-12
    )
    assert res_pct.metrics.quote_status == QuoteStatus.DISCOUNT


def test_eom_schedule_preservation() -> None:
    """Maturity on month-end (Feb 28) must generate Aug 31 coupon dates backward."""
    spec = BondSpec(
        face_value=1000.0,
        coupon_rate=4.0,
        frequency=2,
        settlement_date=date(2026, 10, 15),
        maturity_date=date(2029, 2, 28),
        clean_price=100.0,
    )
    res = analyze_bond(spec)
    assert res.metrics.prev_coupon_date == date(2026, 8, 31)
    assert res.metrics.next_coupon_date == date(2027, 2, 28)
    assert res.cash_flows[1].payment_date == date(2027, 8, 31)
    assert res.cash_flows[2].payment_date == date(2028, 2, 29)


def test_duration_convexity_and_dv01_match_finite_differences() -> None:
    """Analytical Modified Duration, Convexity, and DV01 must match finite differences."""
    spec = BondSpec(
        face_value=1000.0,
        coupon_rate=4.50,
        frequency=2,
        settlement_date=date(2026, 8, 15),
        maturity_date=date(2036, 5, 15),
        clean_price=97.25,
        day_count_convention=DayCountConvention.ACT_ACT,
    )
    res = analyze_bond(spec)
    m = res.metrics

    cfs = np.array([cf.total_cash_flow for cf in res.cash_flows])
    n_pers = np.array([cf.time_in_periods for cf in res.cash_flows])
    y0 = m.ytm_annual_pct / 100.0
    p0 = m.dirty_price_currency
    h = 1e-5

    p_up = price_from_yield(cfs, n_pers, y0 + h, m.compounding_frequency)
    p_dn = price_from_yield(cfs, n_pers, y0 - h, m.compounding_frequency)

    num_mod_dur = -(p_up - p_dn) / (2.0 * h * p0)
    num_conv = (p_up - 2.0 * p0 + p_dn) / ((h**2) * p0)

    assert m.modified_duration == pytest.approx(num_mod_dur, rel=1e-6)
    assert m.convexity == pytest.approx(num_conv, rel=1e-4)
    assert m.dv01_currency == pytest.approx(-m.price_change_plus_1bp, rel=2e-3)


def test_zero_coupon_closed_form_match() -> None:
    """Zero-coupon bond must match closed-form BEY, zero accrued, and Macaulay == T."""
    spec = BondSpec(
        name="Zero 10Y",
        face_value=1000.0,
        coupon_rate=0.0,
        frequency=0,
        settlement_date=date(2026, 5, 15),
        maturity_date=date(2036, 5, 15),
        clean_price=60.0,
        day_count_convention=DayCountConvention.THIRTY_360,
    )
    res = analyze_bond(spec)
    m = res.metrics

    assert m.accrued_interest_currency == 0.0
    assert m.current_yield_pct == 0.0
    assert len(res.cash_flows) == 1

    expected_ytm_pct = 2.0 * ((1000.0 / 600.0) ** (1.0 / (2.0 * 10.0)) - 1.0) * 100.0
    assert m.years_to_maturity == pytest.approx(10.0, abs=1e-12)
    assert m.ytm_annual_pct == pytest.approx(expected_ytm_pct, abs=1e-9)
    assert m.macaulay_duration == pytest.approx(10.0, abs=1e-9)
    assert m.modified_duration == pytest.approx(
        10.0 / (1.0 + expected_ytm_pct / 200.0), abs=1e-9
    )


def test_validation_errors() -> None:
    """Invalid bond contracts must raise Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        BondSpec(
            settlement_date=date(2030, 5, 15),
            maturity_date=date(2030, 5, 15),
            clean_price=100.0,
        )

    with pytest.raises(ValidationError):
        BondSpec(
            coupon_rate=4.0,
            frequency=0,
            settlement_date=date(2026, 5, 15),
            maturity_date=date(2030, 5, 15),
            clean_price=80.0,
        )

    with pytest.raises(ValidationError):
        BondSpec(
            face_value=-100.0,
            settlement_date=date(2026, 5, 15),
            maturity_date=date(2030, 5, 15),
            clean_price=100.0,
        )
