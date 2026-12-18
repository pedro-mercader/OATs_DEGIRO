"""Unit tests for the French OAT fixed-income engine (Annual coupons, ACT/ACT ICMA)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from core.bond_engine import _shift_years, analyze_oat, price_from_yield
from core.models import BondSpec


def test_par_oat_on_coupon_date_ytm_equals_coupon_and_zero_accrued() -> None:
    """On a coupon date at par (100%), accrued interest must be 0 and YTM == coupon_rate."""
    spec = BondSpec(
        name="Par OAT",
        coupon_rate=4.5,
        settlement_date=date(2026, 4, 25),
        maturity_date=date(2031, 4, 25),
        clean_price=100.0,
    )
    m = analyze_oat(spec)

    assert m.accrued_interest_pct == pytest.approx(0.0, abs=1e-12)
    assert m.dirty_price_pct == pytest.approx(100.0, abs=1e-12)
    assert m.ytm_annual_pct == pytest.approx(4.5, abs=1e-9)
    assert m.prev_coupon_date == date(2026, 4, 25)
    assert m.next_coupon_date == date(2027, 4, 25)
    assert m.years_to_maturity == pytest.approx(5.0, abs=1e-12)


def test_act_act_icma_accrued_interest_between_coupons() -> None:
    """Verify exact ACT/ACT ICMA accrued interest on an annual OAT between coupon dates."""
    spec = BondSpec(
        coupon_rate=4.0,
        settlement_date=date(2026, 10, 25),
        maturity_date=date(2038, 10, 25),
        clean_price=95.0,
    )
    # On coupon date: 0 accrued
    assert analyze_oat(spec).accrued_interest_pct == pytest.approx(0.0, abs=1e-12)

    # 182 days into a 365-day coupon period (2025-10-25 -> 2026-10-25)
    mid_spec = BondSpec(
        coupon_rate=4.0,
        settlement_date=date(2026, 4, 25),
        maturity_date=date(2038, 10, 25),
        clean_price=95.0,
    )
    m = analyze_oat(mid_spec)
    expected_accrued = 4.0 * ((date(2026, 4, 25) - date(2025, 10, 25)).days / 365.0)
    assert m.accrued_interest_pct == pytest.approx(expected_accrued, abs=1e-12)
    assert m.dirty_price_pct == pytest.approx(95.0 + expected_accrued, abs=1e-12)


def test_zero_coupon_annual_oat_pricing() -> None:
    """0% coupon OAT (annual ACT/ACT ICMA) must match closed-form yield and duration."""
    spec = BondSpec(
        name="OAT 0% 25NOV29",
        coupon_rate=0.0,
        settlement_date=date(2026, 11, 25),
        maturity_date=date(2029, 11, 25),
        clean_price=90.0,
    )
    m = analyze_oat(spec)
    expected_ytm = ((100.0 / 90.0) ** (1.0 / 3.0) - 1.0) * 100.0

    assert m.accrued_interest_pct == 0.0
    assert m.ytm_annual_pct == pytest.approx(expected_ytm, abs=1e-9)
    assert m.macaulay_duration == pytest.approx(3.0, abs=1e-9)
    assert m.modified_duration == pytest.approx(3.0 / (1.0 + expected_ytm / 100.0), abs=1e-9)


def test_eom_year_shift_leap_year() -> None:
    """End-of-month maturity on Feb 28/29 must preserve Feb end-of-month across leap years."""
    assert _shift_years(date(2029, 2, 28), -1) == date(2028, 2, 29)
    assert _shift_years(date(2028, 2, 29), -1) == date(2027, 2, 28)


def test_duration_and_convexity_match_finite_differences() -> None:
    """Analytical Modified Duration and Convexity must match finite differences."""
    spec = BondSpec(
        coupon_rate=4.50,
        settlement_date=date(2026, 12, 18),
        maturity_date=date(2041, 4, 25),
        clean_price=97.94,
    )
    m = analyze_oat(spec)

    remaining = (date(2027, 4, 25) - date(2026, 12, 18)).days / (
        date(2027, 4, 25) - date(2026, 4, 25)
    ).days
    n_flows = 15
    cfs = np.full(n_flows, 45.0, dtype=np.float64)
    cfs[-1] += 1000.0
    t_years = remaining + np.arange(n_flows, dtype=np.float64)

    y0 = m.ytm_annual_pct / 100.0
    p0 = 1000.0 * (m.dirty_price_pct / 100.0)
    h = 1e-5

    p_up = price_from_yield(cfs, t_years, y0 + h)
    p_dn = price_from_yield(cfs, t_years, y0 - h)

    num_mod_dur = -(p_up - p_dn) / (2.0 * h * p0)
    num_conv = (p_up - 2.0 * p0 + p_dn) / ((h**2) * p0)

    assert m.modified_duration == pytest.approx(num_mod_dur, rel=1e-6)
    assert m.convexity == pytest.approx(num_conv, rel=1e-4)


def test_validation_errors() -> None:
    """Invalid OAT specs must raise ValueError."""
    with pytest.raises(ValueError):
        BondSpec(settlement_date=date(2030, 5, 15), maturity_date=date(2030, 5, 15), clean_price=100.0)

    with pytest.raises(ValueError):
        BondSpec(
            face_value=-100.0,
            settlement_date=date(2026, 5, 15),
            maturity_date=date(2030, 5, 15),
            clean_price=100.0,
        )

    with pytest.raises(ValueError):
        BondSpec(
            settlement_date=date(2026, 5, 15),
            maturity_date=date(2030, 5, 15),
            clean_price=0.0,
        )

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            BondSpec(
                settlement_date=date(2026, 5, 15),
                maturity_date=date(2030, 5, 15),
                clean_price=bad_val,
            )
