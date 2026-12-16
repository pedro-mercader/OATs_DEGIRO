"""Euronext Paris (XPAR) 5-session market data and liquidity client for French OATs.

Downloads official Euronext Paris historical CSVs
(`live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{ISIN}-XPAR`)
in parallel over pooled TLS connections, with offline fallback to reference clean
prices in `listado_de_oat_disponibles_en_degiro.md`.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Optional

import requests
from requests.adapters import HTTPAdapter

from core.oat_catalog import OatCatalogEntry

try:
    from zoneinfo import ZoneInfo

    _PARIS_TZ = ZoneInfo("Europe/Paris")
except Exception:  # pragma: no cover - fallback when tzdata is absent
    _PARIS_TZ = timezone(timedelta(hours=1))

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

SOURCE_EURONEXT_LIVE = "Euronext Paris (XPAR)"
SOURCE_REFERENCE_MD = "Referencia DEGIRO (MD)"
SOURCE_UNAVAILABLE = "Sin cotización"


@dataclass(frozen=True)
class EuronextHistory5D:
    """5-session trading summary parsed from Euronext Paris official historical CSV."""

    avg_volume_5d: float
    avg_turnover_5d: float
    trades_5d: int
    active_sessions_5d: int
    sessions_count: int
    last_close: Optional[float]
    last_active_trade_date: Optional[date]
    latest_row_date: Optional[date]


@dataclass(frozen=True)
class MarketQuote:
    """Normalized Euronext Paris quote and 5-session liquidity snapshot for an OAT."""

    ticker: str
    clean_price: Optional[float]
    avg_volume_5d: Optional[float]  # 5-session average daily nominal EUR (Euronext CSV)
    avg_turnover_5d: Optional[float]  # 5-session average daily effective EUR (Euronext CSV)
    trades_5d: Optional[int]  # Total trades across last 5 sessions
    active_sessions_5d: Optional[int]  # Sessions with volume > 0 out of last 5
    sessions_5d_count: Optional[int]  # Usually 5
    last_active_trade_date: Optional[date]  # Most recent date with actual volume > 0
    market_time: Optional[datetime]
    stale_business_days: Optional[int]
    price_freshness: str  # "Actualizado", "Reciente (2d)", "Desfasado (Xd)", "Referencia (MD)", "Sin datos"
    liquidity_tier: str  # "Alta", "Media", "Baja", "Sin datos"
    source: str
    is_live: bool

    @property
    def is_stale(self) -> bool:
        """True when the last recorded trade is older than 2 business days."""
        return self.stale_business_days is not None and self.stale_business_days > 2


def _latest_trading_weekday(ref_date: date) -> date:
    """Snap Saturday/Sunday back to Friday so weekend checks don't overcount stale days."""
    wd = ref_date.weekday()
    if wd == 5:  # Saturday
        return ref_date - timedelta(days=1)
    if wd == 6:  # Sunday
        return ref_date - timedelta(days=2)
    return ref_date


def business_days_since_date(
    trade_date: Optional[date],
    now: Optional[datetime] = None,
) -> Optional[int]:
    """Count Euronext business days elapsed between `trade_date` and latest trading weekday."""
    if trade_date is None:
        return None
    now_paris = (now or datetime.now(tz=_PARIS_TZ)).astimezone(_PARIS_TZ)
    ref_date = _latest_trading_weekday(now_paris.date())
    if trade_date >= ref_date:
        return 0

    days = 0
    cursor = trade_date + timedelta(days=1)
    while cursor <= ref_date:
        if cursor.weekday() < 5:
            days += 1
        cursor += timedelta(days=1)
    return days


def classify_price_freshness(
    stale_business_days: Optional[int],
    is_live: bool,
    has_price: bool = True,
    exceeded_lookback: bool = False,
) -> str:
    """Classify quote freshness based on business days since last actual Euronext trade."""
    if not has_price:
        return "Sin datos"
    if not is_live or stale_business_days is None:
        return "Referencia (MD)"
    if exceeded_lookback:
        return f"Desfasado (>{stale_business_days}d)"
    if stale_business_days <= 1:
        return "Actualizado"
    if stale_business_days == 2:
        return "Reciente (2d)"
    return f"Desfasado ({stale_business_days}d)"


def classify_liquidity(
    avg_volume_5d: Optional[float],
    active_sessions_5d: Optional[int] = None,
) -> str:
    """Classify Euronext Paris 5-session liquidity into Alta / Media / Baja / Sin datos.

    Requires both sufficient average daily volume AND trading consistency
    (`active_sessions_5d >= 3`) for 'Alta' so a single block trade cannot be misclassified.
    """
    if avg_volume_5d is None:
        return "Sin datos"
    active = active_sessions_5d if active_sessions_5d is not None else 0
    if avg_volume_5d >= 10_000.0 and active >= 3:
        return "Alta"
    if avg_volume_5d >= 2_000.0 and active >= 1:
        return "Media"
    return "Baja"


def _to_float(val: object) -> Optional[float]:
    if val is None:
        return None
    try:
        cleaned = str(val).replace(",", "").strip()
        if not cleaned or cleaned == "-":
            return None
        f = float(cleaned)
        return f if f == f else None  # reject NaN
    except (TypeError, ValueError):
        return None


def _to_int(val: object) -> Optional[int]:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _parse_row_date(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    s = raw.strip()
    if len(s) == 10 and s[2] == "/" and s[5] == "/":
        try:
            return date(int(s[6:10]), int(s[3:5]), int(s[0:2]))
        except ValueError:
            return None
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            return date(int(s[0:4]), int(s[5:7]), int(s[8:10]))
        except ValueError:
            return None
    return None


def _parse_euronext_history_csv(csv_text: str, window_sessions: int = 5) -> Optional[EuronextHistory5D]:
    """Parse Euronext Paris `getFullDownloadAjax` CSV into a 5-session liquidity summary."""
    lines = csv_text.lstrip("\ufeff").splitlines()
    header_idx = next((i for i, line in enumerate(lines) if line.startswith("Date;")), None)
    if header_idx is None:
        return None

    reader = csv.reader(lines[header_idx:], delimiter=";")
    header = next(reader, None)
    if not header:
        return None

    col_idx = {col.strip(): idx for idx, col in enumerate(header)}
    i_date = col_idx.get("Date")
    i_close = col_idx.get("Close")
    i_last = col_idx.get("Last")
    i_shares = col_idx.get("Number of Shares")
    i_trades = col_idx.get("Number of Trades")
    i_turn = col_idx.get("Turnover")
    if i_date is None or i_shares is None:
        return None

    latest_row_date: Optional[date] = None
    last_close: Optional[float] = None
    last_active_date: Optional[date] = None

    vol_sum = 0.0
    turn_sum = 0.0
    trades_sum = 0
    active = 0
    n = 0

    for row_num, row in enumerate(reader):
        if not row or len(row) <= i_shares:
            continue

        if row_num == 0:
            latest_row_date = _parse_row_date(row[i_date])
            close_raw = row[i_close] if (i_close is not None and len(row) > i_close) else None
            last_raw = row[i_last] if (i_last is not None and len(row) > i_last) else None
            last_close = _to_float(close_raw or last_raw)

        vol = _to_float(row[i_shares]) or 0.0
        if last_active_date is None and vol > 0.0:
            last_active_date = _parse_row_date(row[i_date])

        if n < window_sessions:
            vol_sum += vol
            if i_turn is not None and len(row) > i_turn:
                turn_sum += _to_float(row[i_turn]) or 0.0
            if i_trades is not None and len(row) > i_trades:
                trades_sum += _to_int(row[i_trades]) or 0
            if vol > 0.0:
                active += 1
            n += 1
        elif last_active_date is not None:
            break

    if n == 0:
        return None

    return EuronextHistory5D(
        avg_volume_5d=vol_sum / n,
        avg_turnover_5d=turn_sum / n,
        trades_5d=trades_sum,
        active_sessions_5d=active,
        sessions_count=n,
        last_close=last_close,
        last_active_trade_date=last_active_date,
        latest_row_date=latest_row_date,
    )


def _fetch_euronext_history_single(
    session: requests.Session,
    isin: str,
    start_iso: str,
    end_iso: str,
    window_sessions: int = 5,
    timeout: float = 10.0,
) -> Optional[EuronextHistory5D]:
    """Download recent Euronext Paris official historical CSV for a single ISIN."""
    try:
        resp = session.get(
            f"https://live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{isin}-XPAR",
            params={
                "format": "csv",
                "decimal_separator": ".",
                "date_form": "d/m/Y",
                "adjusted": "Y",
                "startdate": start_iso,
                "enddate": end_iso,
            },
            timeout=timeout,
        )
        if resp.status_code != 200 or not resp.text:
            return None
        return _parse_euronext_history_csv(resp.text, window_sessions=window_sessions)
    except Exception:
        return None


def _fetch_euronext_5d_batch(
    entries: list[OatCatalogEntry],
    timeout: float = 10.0,
) -> dict[str, EuronextHistory5D]:
    """Fetch 5-session Euronext Paris historical summaries in parallel with pooled TLS sockets."""
    with_isin = [e for e in entries if e.isin]
    if not with_isin:
        return {}

    workers = min(12, len(with_isin))
    end_d = date.today()
    start_iso = (end_d - timedelta(days=30)).isoformat()
    end_iso = end_d.isoformat()

    results: dict[str, EuronextHistory5D] = {}
    with requests.Session() as session:
        adapter = HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
        session.mount("https://", adapter)
        session.headers.update({"User-Agent": _USER_AGENT, "X-Requested-With": "XMLHttpRequest"})

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _fetch_euronext_history_single,
                    session,
                    e.isin,
                    start_iso,
                    end_iso,
                    5,
                    timeout,
                ): e
                for e in with_isin
                if e.isin
            }
            for fut in as_completed(futures):
                entry = futures[fut]
                try:
                    hist = fut.result()
                    if hist is not None:
                        results[entry.ticker] = hist
                except Exception:
                    pass
    return results


def _merge_euronext_5d(quote: MarketQuote, hist: EuronextHistory5D) -> MarketQuote:
    """Enrich a reference MarketQuote with official 5-session Euronext Paris data."""
    has_live_close = hist.last_close is not None and hist.last_close > 0
    clean_price = hist.last_close if has_live_close else quote.clean_price
    is_live = has_live_close

    ref_d = hist.latest_row_date or hist.last_active_trade_date
    market_time = (
        datetime(ref_d.year, ref_d.month, ref_d.day, tzinfo=_PARIS_TZ)
        if ref_d is not None
        else quote.market_time
    )

    exceeded_lookback = False
    if hist.last_active_trade_date is not None:
        stale_days = business_days_since_date(hist.last_active_trade_date)
    elif hist.active_sessions_5d == 0:
        stale_days = 20
        exceeded_lookback = True
    else:
        stale_days = None

    freshness = classify_price_freshness(
        stale_days,
        is_live=is_live,
        has_price=clean_price is not None and clean_price > 0,
        exceeded_lookback=exceeded_lookback,
    )
    tier = classify_liquidity(
        avg_volume_5d=hist.avg_volume_5d,
        active_sessions_5d=hist.active_sessions_5d,
    )

    return replace(
        quote,
        clean_price=clean_price,
        avg_volume_5d=hist.avg_volume_5d,
        avg_turnover_5d=hist.avg_turnover_5d,
        trades_5d=hist.trades_5d,
        active_sessions_5d=hist.active_sessions_5d,
        sessions_5d_count=hist.sessions_count,
        last_active_trade_date=hist.last_active_trade_date,
        market_time=market_time,
        stale_business_days=stale_days,
        price_freshness=freshness,
        liquidity_tier=tier,
        source=SOURCE_EURONEXT_LIVE if is_live else quote.source,
        is_live=is_live,
    )


def _fallback_reference_quote(entry: OatCatalogEntry) -> MarketQuote:
    has_ref = entry.ref_price is not None and entry.ref_price > 0
    return MarketQuote(
        ticker=entry.ticker,
        clean_price=entry.ref_price if has_ref else None,
        avg_volume_5d=None,
        avg_turnover_5d=None,
        trades_5d=None,
        active_sessions_5d=None,
        sessions_5d_count=None,
        last_active_trade_date=None,
        market_time=None,
        stale_business_days=None,
        price_freshness=classify_price_freshness(None, is_live=False, has_price=has_ref),
        liquidity_tier="Sin datos",
        source=SOURCE_REFERENCE_MD if has_ref else SOURCE_UNAVAILABLE,
        is_live=False,
    )


def fetch_euronext_oat_quotes(
    entries: Iterable[OatCatalogEntry],
    timeout: float = 10.0,
) -> dict[str, MarketQuote]:
    """Fetch official Euronext Paris 5-session CSVs concurrently with offline MD fallback."""
    entry_list = list(entries)
    hist_map = _fetch_euronext_5d_batch(entry_list, timeout=timeout)

    quotes: dict[str, MarketQuote] = {}
    for entry in entry_list:
        base_quote = _fallback_reference_quote(entry)
        hist = hist_map.get(entry.ticker)
        quotes[entry.ticker] = _merge_euronext_5d(base_quote, hist) if hist is not None else base_quote

    return quotes
