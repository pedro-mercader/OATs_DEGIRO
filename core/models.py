"""Core data models for French OAT valuation (Annual coupons, ACT/ACT ICMA)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class BondSpec:
    """Contractual specification for a French OAT (annual coupon, ACT/ACT ICMA, % of par)."""

    settlement_date: date
    maturity_date: date
    clean_price: float
    coupon_rate: float = 0.0
    face_value: float = 1000.0
    name: str = "OAT"

    def __post_init__(self) -> None:
        if self.face_value <= 0.0:
            raise ValueError("face_value must be strictly positive.")
        if self.clean_price <= 0.0:
            raise ValueError("clean_price must be strictly positive.")
        if not (0.0 <= self.coupon_rate <= 100.0):
            raise ValueError("coupon_rate must be between 0 and 100.")
        if self.maturity_date <= self.settlement_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"settlement_date ({self.settlement_date})."
            )

    @property
    def coupon_rate_decimal(self) -> float:
        """Annual coupon rate in decimal form (e.g. 4.25 -> 0.0425)."""
        return self.coupon_rate / 100.0

    @property
    def clean_price_currency(self) -> float:
        """Clean price in currency units."""
        return self.face_value * (self.clean_price / 100.0)


@dataclass(frozen=True)
class BondMetrics:
    """Valuation, yield, and interest-rate risk metrics for a French OAT."""

    prev_coupon_date: date
    next_coupon_date: date
    years_to_maturity: float
    clean_price_pct: float
    accrued_interest_pct: float
    dirty_price_pct: float
    ytm_annual_pct: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
