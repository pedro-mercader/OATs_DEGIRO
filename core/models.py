"""Data models and validation schemas for OAT fixed-income analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class DayCountConvention(str, Enum):
    """Supported institutional day-count conventions."""

    ACT_ACT = "ACT/ACT"
    THIRTY_360 = "30/360"
    ACT_365 = "ACT/365"


class PriceInputMode(str, Enum):
    """Whether clean_price is expressed in % of par or currency."""

    PERCENT_OF_PAR = "percent_of_par"
    CURRENCY = "currency"


class QuoteStatus(str, Enum):
    """Market trading status relative to par."""

    PAR = "A la par"
    DISCOUNT = "Bajo la par (Descuento)"
    PREMIUM = "Sobre la par (Prima)"


class BondSpec(BaseModel):
    """Validated contractual and market specification of a fixed-income bond."""

    name: str = Field(default="Bono Individual", min_length=1, max_length=120)
    face_value: float = Field(default=1000.0, gt=0.0, description="Par / nominal value.")
    coupon_rate: float = Field(
        default=4.25,
        ge=0.0,
        le=100.0,
        description="Annual coupon rate in percentage (e.g., 4.25 for 4.25%).",
    )
    frequency: Literal[0, 1, 2, 4] = Field(
        default=1,
        description="Coupon payments per year: 1=Annual, 2=Semi-annual, 4=Quarterly, 0=Zero-coupon.",
    )
    settlement_date: date = Field(..., description="Settlement / purchase date (YYYY-MM-DD).")
    maturity_date: date = Field(..., description="Maturity date (YYYY-MM-DD).")
    clean_price: float = Field(
        default=98.50,
        gt=0.0,
        description="Quoted clean price (% of par or monetary amount depending on price_mode).",
    )
    price_mode: PriceInputMode = Field(
        default=PriceInputMode.PERCENT_OF_PAR,
        description="Unit for clean_price.",
    )
    day_count_convention: DayCountConvention = Field(
        default=DayCountConvention.ACT_ACT,
        description="Day count convention: ACT/ACT, 30/360, or ACT/365.",
    )

    @model_validator(mode="after")
    def _validate_contract(self) -> "BondSpec":
        if self.maturity_date <= self.settlement_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"settlement_date ({self.settlement_date})."
            )
        if self.frequency == 0 and self.coupon_rate > 0.0:
            raise ValueError(
                "Zero-coupon bonds (frequency=0) must have coupon_rate == 0.0."
            )
        return self

    @property
    def coupon_rate_decimal(self) -> float:
        """Annual coupon rate in decimal form (e.g., 0.0425)."""
        return self.coupon_rate / 100.0

    @property
    def clean_price_currency(self) -> float:
        """Clean price converted to currency units."""
        if self.price_mode == PriceInputMode.PERCENT_OF_PAR:
            return self.face_value * (self.clean_price / 100.0)
        return self.clean_price

    @property
    def clean_price_pct(self) -> float:
        """Clean price expressed as a percentage of par (e.g., 98.50)."""
        if self.price_mode == PriceInputMode.PERCENT_OF_PAR:
            return self.clean_price
        return (self.clean_price / self.face_value) * 100.0

    def to_percent_of_par(self, currency_price: float) -> float:
        """Convert a currency amount to % of par."""
        return (currency_price / self.face_value) * 100.0


@dataclass(frozen=True)
class AccruedPeriodInfo:
    """Day-count and period-fraction breakdown for the settlement coupon period."""

    accrued_days: int
    period_days: int
    actual_accrued_days: int
    actual_period_days: int
    accrual_year_fraction: float
    period_fraction_elapsed: float
    remaining_period_fraction: float


@dataclass(frozen=True)
class CashFlowRow:
    """Single future cash flow with discounting and present value."""

    period_index: int
    payment_date: date
    period_days: int
    time_in_periods: float
    time_in_years: float
    coupon: float
    principal: float
    total_cash_flow: float
    discount_factor: float
    present_value: float
    pv_weight_pct: float


@dataclass(frozen=True)
class BondMetrics:
    """Valuation, yield, and interest-rate risk metrics for a bond."""

    prev_coupon_date: Optional[date]
    next_coupon_date: date
    compounding_frequency: int
    accrued_days: int
    period_days: int
    period_fraction_elapsed: float
    years_to_maturity: float

    clean_price_currency: float
    clean_price_pct: float
    accrued_interest_currency: float
    accrued_interest_pct: float
    dirty_price_currency: float
    dirty_price_pct: float
    quote_status: QuoteStatus

    current_yield_pct: float
    ytm_annual_pct: float
    ytm_periodic_pct: float

    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01_currency: float
    dv01_pct_of_par: float
    price_change_plus_1bp: float


@dataclass(frozen=True)
class BondAnalysisResult:
    """Output bundle returned by the quantitative bond engine."""

    spec: BondSpec
    metrics: BondMetrics
    cash_flows: list[CashFlowRow]
