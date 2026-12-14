"""Parser and catalog for French OATs available on DEGIRO (Euronext Paris)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from core.models import BondSpec, DayCountConvention, PriceInputMode

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "listado_de_oat_disponibles_en_degiro.md"

_ROW_RE = re.compile(
    r"^\|\s*\*\*(?P<name>[^*]+)\*\*\s*"
    r"\|\s*`(?P<ticker>[^`]+)`\s*"
    r"\|\s*(?P<coupon>[^|]+?)\s*"
    r"\|\s*(?P<maturity>\d{2}/\d{2}/\d{4})\s*"
    r"\|\s*(?P<price>[^|]+?)\s*\|$"
)

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{10}$")

# Official Euronext Paris (XPAR) ISINs for the 25 OATs in listado_de_oat_disponibles_en_degiro.md
KNOWN_TICKER_TO_ISIN: dict[str, str] = {
    "ETAPR": "FR001400AIN5",
    "ETANH": "FR0013286192",
    "ETANM": "FR0013341682",
    "ETAPY": "FR001400HI98",
    "ETACW": "FR0000571218",
    "ETANS": "FR0013407236",
    "ETANW": "FR0013451507",
    "ETAPC": "FR0013516549",
    "ETAMP": "FR0012993103",
    "ETAAH": "FR0000187635",
    "ETANJ": "FR0013313582",
    "FR001400QMF9": "FR001400QMF9",
    "ETAFE": "FR0010070060",
    "ETAMV": "FR0013154044",
    "ETAHK": "FR0010371401",
    "ETAHZ": "FR0010773192",
    "ETAPI": "FR0014002JM6",
    "ETANF": "FR0013257524",
    "FR001400NEF3": "FR001400NEF3",
    "ETANR": "FR0013404969",
    "ETANZ": "FR0013480613",
    "ETAGI": "FR0010171975",
    "ETALD": "FR0010870956",
    "ETAMU": "FR0013154028",
    "ETAQA": "FR001400JI88",
}

_MONTHS_ES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}


@dataclass(frozen=True)
class OatCatalogEntry:
    """Static contractual metadata for an OAT listed on DEGIRO / Euronext Paris."""

    name: str
    ticker: str
    isin: Optional[str]
    yahoo_symbol: str
    coupon_rate: float
    maturity_date: date
    ref_price: Optional[float]
    is_inflation_linked: bool

    @property
    def short_label(self) -> str:
        """Short label for scatter plot annotations (e.g. '4.50% Abr41')."""
        prefix = "OAT€i " if self.is_inflation_linked else ""
        mon = _MONTHS_ES[self.maturity_date.month]
        yr = self.maturity_date.year % 100
        return f"{prefix}{self.coupon_rate:.2f}% {mon}{yr:02d}"

    def to_bond_spec(
        self,
        clean_price: float,
        settlement_date: date,
        face_value: float = 1000.0,
    ) -> BondSpec:
        """Convert this OAT into a validated BondSpec using French OAT conventions (Annual, ACT/ACT)."""
        return BondSpec(
            name=self.name,
            face_value=face_value,
            coupon_rate=self.coupon_rate,
            frequency=1,
            settlement_date=settlement_date,
            maturity_date=self.maturity_date,
            clean_price=clean_price,
            price_mode=PriceInputMode.PERCENT_OF_PAR,
            day_count_convention=DayCountConvention.ACT_ACT,
        )


def default_euronext_settlement_date(today: Optional[date] = None) -> date:
    """Compute standard T+2 business-day settlement date for Euronext Paris OATs."""
    d = today or date.today()
    business_days = 0
    while business_days < 2:
        d += timedelta(days=1)
        if d.weekday() < 5:
            business_days += 1
    return d


def _parse_spanish_float(raw: str) -> Optional[float]:
    """Parse Spanish-formatted numbers like '€ 97,06' or '0,75 %'."""
    cleaned = raw.replace("€", "").replace("%", "").replace("\u00a0", "").strip()
    if not cleaned or cleaned.startswith("*"):
        return None
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    else:
        cleaned = cleaned.replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def load_oat_catalog(path: Path | str = DEFAULT_CATALOG_PATH) -> list[OatCatalogEntry]:
    """Parse all OAT entries from `listado_de_oat_disponibles_en_degiro.md`."""
    catalog_path = Path(path)
    if not catalog_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de catálogo OAT: {catalog_path}")

    text = catalog_path.read_text(encoding="utf-8")
    entries: list[OatCatalogEntry] = []
    seen_tickers: set[str] = set()
    in_linker_section = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("### "):
            heading_upper = line[4:].upper()
            in_linker_section = "INDEXAD" in heading_upper or "OAT€I" in heading_upper
            continue

        match = _ROW_RE.match(line)
        if not match:
            continue

        name = match.group("name").strip()
        ticker = match.group("ticker").strip().upper()
        if ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)

        coupon = _parse_spanish_float(match.group("coupon"))
        if coupon is None:
            continue

        maturity = datetime.strptime(match.group("maturity"), "%d/%m/%Y").date()
        ref_price = _parse_spanish_float(match.group("price"))
        isin = ticker if _ISIN_RE.match(ticker) else KNOWN_TICKER_TO_ISIN.get(ticker)
        is_linker = in_linker_section or "OATEI" in name.upper()

        entries.append(
            OatCatalogEntry(
                name=name,
                ticker=ticker,
                isin=isin,
                yahoo_symbol=f"{ticker}.PA",
                coupon_rate=coupon,
                maturity_date=maturity,
                ref_price=ref_price,
                is_inflation_linked=is_linker,
            )
        )

    entries.sort(key=lambda e: (e.is_inflation_linked, e.maturity_date, e.coupon_rate))
    return entries
