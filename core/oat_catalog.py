"""Parser and catalog for French OATs available on DEGIRO (Euronext Paris)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from core.models import BondSpec

try:
    from zoneinfo import ZoneInfo

    PARIS_TZ = ZoneInfo("Europe/Paris")
except Exception:  # pragma: no cover - fallback when tzdata is absent
    PARIS_TZ = timezone(timedelta(hours=1))


def paris_today(now: Optional[datetime] = None) -> date:
    """Return the current calendar date in Europe/Paris time."""
    ref = now.astimezone(PARIS_TZ) if now is not None else datetime.now(tz=PARIS_TZ)
    return ref.date()

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "listado_de_oat_disponibles_en_degiro.md"

_ROW_RE = re.compile(
    r"^\|\s*\*\*(?P<name>[^*]+)\*\*\s*"
    r"\|\s*`(?P<ticker>[^`]+)`\s*"
    r"\|\s*(?P<coupon>[^|]+?)\s*"
    r"\|\s*(?P<maturity>\d{2}/\d{2}/\d{4})\s*"
    r"\|\s*(?P<price>[^|]+?)\s*\|$"
)

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{10}$")

# Official Euronext Paris (XPAR) ISINs for the 24 OATs in listado_de_oat_disponibles_en_degiro.md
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
    coupon_rate: float
    maturity_date: date
    ref_price: Optional[float]

    @property
    def short_label(self) -> str:
        """Short label for scatter plot annotations (e.g. '4.50% Abr41')."""
        mon = _MONTHS_ES[self.maturity_date.month]
        yr = self.maturity_date.year % 100
        return f"{self.coupon_rate:.2f}% {mon}{yr:02d}"

    def to_bond_spec(
        self,
        clean_price: float,
        settlement_date: date,
        face_value: float = 1000.0,
    ) -> BondSpec:
        """Convert this OAT into a validated BondSpec (Annual coupons, ACT/ACT ICMA)."""
        return BondSpec(
            name=self.name,
            face_value=face_value,
            coupon_rate=self.coupon_rate,
            settlement_date=settlement_date,
            maturity_date=self.maturity_date,
            clean_price=clean_price,
        )


def default_euronext_settlement_date(today: Optional[date] = None) -> date:
    """Compute standard T+2 business-day settlement date for Euronext Paris OATs."""
    d = today or paris_today()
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

    for raw_line in text.splitlines():
        line = raw_line.strip()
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

        entries.append(
            OatCatalogEntry(
                name=name,
                ticker=ticker,
                isin=isin,
                coupon_rate=coupon,
                maturity_date=maturity,
                ref_price=ref_price,
            )
        )

    entries.sort(key=lambda e: (e.maturity_date, e.coupon_rate))
    return entries
