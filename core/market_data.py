"""Euronext Paris (XPAR) live/delayed market data and 5-session liquidity client for French OATs.

Combines:
1. Official Euronext Paris historical CSV (`live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{ISIN}-XPAR`)
   for exact 5-session average daily volume, turnover, trade count, active sessions, and true last trade date.
2. Yahoo Finance Euronext Paris `.PA` batch quotes (`v7/finance/quote` + `v8/finance/chart` fallback)
   for intraday price, Bid/Ask spread during market hours, and live volume.
3. Offline fallback to reference clean prices from `listado_de_oat_disponibles_en_degiro.md`.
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
    """Normalized market quote and Euronext Paris liquidity snapshot for an OAT."""

    ticker: str
    symbol: str
    clean_price: Optional[float]
    previous_close: Optional[float]
    change_pct: Optional[float]
    day_high: Optional[float]
    day_low: Optional[float]
    volume: Optional[int]  # Last-session nominal EUR traded on Euronext Paris
    turnover_eur: Optional[float]  # Approx. effective EUR = volume * clean_price / 100
    avg_volume_5d: Optional[float]  # 5-session average daily nominal EUR (Euronext CSV)
    avg_turnover_5d: Optional[float]  # 5-session average daily effective EUR (Euronext CSV)
    trades_5d: Optional[int]  # Total number of trades across last 5 sessions
    active_sessions_5d: Optional[int]  # Sessions with volume > 0 out of last 5
    sessions_5d_count: Optional[int]  # Usually 5
    last_active_trade_date: Optional[date]  # Most recent date with actual volume > 0
    bid: Optional[float]
    ask: Optional[float]
    bid_size: Optional[int]
    ask_size: Optional[int]
    spread_bps: Optional[float]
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

    @property
    def primary_volume(self) -> Optional[float]:
        """Preferred liquidity metric: 5-session average volume, falling back to 1-day volume."""
        if self.avg_volume_5d is not None:
            return self.avg_volume_5d
        return float(self.volume) if self.volume is not None else None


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


def business_days_since_trade(
    market_time: Optional[datetime],
    now: Optional[datetime] = None,
) -> Optional[int]:
    """Count Euronext business days elapsed between `market_time` and latest trading weekday."""
    if market_time is None:
        return None
    trade_date = market_time.astimezone(_PARIS_TZ).date()
    return business_days_since_date(trade_date, now=now)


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
    volume: Optional[int],
    turnover_eur: Optional[float] = None,
    avg_volume_5d: Optional[float] = None,
    active_sessions_5d: Optional[int] = None,
) -> str:
    """Classify Euronext Paris retail order-book liquidity into Alta / Media / Baja.

    When 5-session Euronext historical data is available, requires both sufficient average
    daily volume AND trading consistency (`active_sessions_5d >= 3`) for 'Alta' so a single
    one-off block trade cannot be misclassified as high daily liquidity.
    """
    if avg_volume_5d is not None:
        active = active_sessions_5d if active_sessions_5d is not None else 0
        if avg_volume_5d >= 10_000.0 and active >= 3:
            return "Alta"
        if avg_volume_5d >= 2_000.0 and active >= 1:
            return "Media"
        return "Baja"

    if volume is None or volume <= 0:
        return "Sin datos"
    eff = turnover_eur if turnover_eur is not None else float(volume)
    if volume >= 15_000 or eff >= 12_000.0:
        return "Alta"
    if volume >= 3_000 or eff >= 2_500.0:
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
    if f is None:
        return None
    return int(round(f))


def _to_paris_dt(ts: object) -> Optional[datetime]:
    val = _to_float(ts)
    if val is None or val <= 0:
        return None
    try:
        return datetime.fromtimestamp(val, tz=timezone.utc).astimezone(_PARIS_TZ)
    except (OSError, OverflowError, ValueError):
        return None


def _compute_spread_bps(bid: Optional[float], ask: Optional[float]) -> Optional[float]:
    if bid is None or ask is None or bid <= 0.0 or ask <= 0.0 or ask < bid:
        return None
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return None
    return ((ask - bid) / mid) * 10_000.0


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
            # Already collected the 5-session window AND found the latest active trade date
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


def _make_pooled_session(pool_size: int = 12, extra_headers: Optional[dict[str, str]] = None) -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    headers = {"User-Agent": _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    session.headers.update(headers)
    return session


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
    with _make_pooled_session(
        pool_size=workers, extra_headers={"X-Requested-With": "XMLHttpRequest"}
    ) as euronext_session:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _fetch_euronext_history_single,
                    euronext_session,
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


def _build_quote_from_v7_item(ticker: str, item: dict) -> MarketQuote:
    symbol = str(item.get("symbol") or f"{ticker}.PA")
    price = _to_float(item.get("regularMarketPrice"))
    prev_close = _to_float(item.get("regularMarketPreviousClose"))
    change_pct = _to_float(item.get("regularMarketChangePercent"))
    if change_pct is None and price is not None and prev_close and prev_close > 0:
        change_pct = ((price - prev_close) / prev_close) * 100.0

    day_high = _to_float(item.get("regularMarketDayHigh"))
    day_low = _to_float(item.get("regularMarketDayLow"))
    volume = _to_int(item.get("regularMarketVolume"))
    turnover = (
        float(volume) * (price / 100.0)
        if volume is not None and volume > 0 and price is not None and price > 0
        else None
    )

    raw_bid = _to_float(item.get("bid"))
    raw_ask = _to_float(item.get("ask"))
    bid = raw_bid if raw_bid is not None and raw_bid > 0 else None
    ask = raw_ask if raw_ask is not None and raw_ask > 0 else None
    bid_size = _to_int(item.get("bidSize")) if bid is not None else None
    ask_size = _to_int(item.get("askSize")) if ask is not None else None
    spread_bps = _compute_spread_bps(bid, ask)

    market_time = _to_paris_dt(item.get("regularMarketTime"))
    is_live = price is not None and price > 0
    stale_days = business_days_since_trade(market_time) if is_live else None
    freshness = classify_price_freshness(stale_days, is_live=is_live, has_price=is_live)
    tier = classify_liquidity(volume, turnover)

    return MarketQuote(
        ticker=ticker,
        symbol=symbol,
        clean_price=price,
        previous_close=prev_close,
        change_pct=change_pct,
        day_high=day_high,
        day_low=day_low,
        volume=volume,
        turnover_eur=turnover,
        avg_volume_5d=None,
        avg_turnover_5d=None,
        trades_5d=None,
        active_sessions_5d=None,
        sessions_5d_count=None,
        last_active_trade_date=None,
        bid=bid,
        ask=ask,
        bid_size=bid_size,
        ask_size=ask_size,
        spread_bps=spread_bps,
        market_time=market_time,
        stale_business_days=stale_days,
        price_freshness=freshness,
        liquidity_tier=tier,
        source=SOURCE_EURONEXT_LIVE,
        is_live=is_live,
    )


def _merge_euronext_5d(quote: MarketQuote, hist: EuronextHistory5D) -> MarketQuote:
    """Enrich a MarketQuote with official 5-session Euronext Paris volume & trade recency."""
    if quote.is_live and quote.clean_price and quote.clean_price > 0:
        clean_price = quote.clean_price
    elif hist.last_close is not None and hist.last_close > 0:
        clean_price = hist.last_close
    else:
        clean_price = quote.clean_price

    is_live = quote.is_live or (hist.last_close is not None and hist.last_close > 0)

    market_time = quote.market_time
    if market_time is None:
        ref_d = hist.latest_row_date or hist.last_active_trade_date
        if ref_d is not None:
            market_time = datetime(ref_d.year, ref_d.month, ref_d.day, tzinfo=_PARIS_TZ)

    # Prefer true last active trade date (volume > 0) for staleness when available
    exceeded_lookback = False
    if hist.last_active_trade_date is not None:
        stale_days = business_days_since_date(hist.last_active_trade_date)
    elif hist.active_sessions_5d == 0:
        # No trades found even in the 30-day lookback window
        stale_days = max(quote.stale_business_days or 0, 20)
        exceeded_lookback = True
    else:
        stale_days = quote.stale_business_days

    freshness = classify_price_freshness(
        stale_days,
        is_live=is_live,
        has_price=clean_price is not None and clean_price > 0,
        exceeded_lookback=exceeded_lookback,
    )
    tier = classify_liquidity(
        volume=quote.volume,
        turnover_eur=quote.turnover_eur,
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


def _fetch_v7_batch(
    session: requests.Session,
    entries: list[OatCatalogEntry],
    timeout: float = 10.0,
) -> dict[str, MarketQuote]:
    """Fetch all OAT quotes in a single Yahoo Finance v7 batch request."""
    session.get("https://fc.yahoo.com", timeout=timeout)
    crumb_resp = session.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=timeout)
    crumb_resp.raise_for_status()
    crumb = crumb_resp.text.strip()
    if not crumb or "<" in crumb:
        raise ValueError("Invalid Yahoo Finance crumb response.")

    symbol_to_ticker = {e.yahoo_symbol.upper(): e.ticker for e in entries}
    symbols_param = ",".join(e.yahoo_symbol for e in entries)

    resp = session.get(
        "https://query2.finance.yahoo.com/v7/finance/quote",
        params={"symbols": symbols_param, "crumb": crumb},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    results = payload.get("quoteResponse", {}).get("result", [])

    quotes: dict[str, MarketQuote] = {}
    for item in results:
        sym = str(item.get("symbol", "")).upper()
        ticker = symbol_to_ticker.get(sym)
        if not ticker:
            continue
        q = _build_quote_from_v7_item(ticker, item)
        if q.clean_price is not None and q.clean_price > 0:
            quotes[ticker] = q
    return quotes


def _fetch_v8_single(
    entry: OatCatalogEntry,
    timeout: float = 8.0,
) -> Optional[MarketQuote]:
    """Fallback per-symbol fetch via Yahoo Finance v8 chart endpoint (no crumb needed)."""
    try:
        resp = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{entry.yahoo_symbol}",
            params={"range": "5d", "interval": "1d"},
            headers={"User-Agent": _USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        chart_results = resp.json().get("chart", {}).get("result")
        if not chart_results:
            return None
        meta = chart_results[0].get("meta") or {}
        price = _to_float(meta.get("regularMarketPrice"))
        if price is None or price <= 0:
            return None
        prev_close = _to_float(meta.get("chartPreviousClose") or meta.get("previousClose"))
        change_pct = _to_float(meta.get("regularMarketChangePercent"))
        if change_pct is None and prev_close and prev_close > 0:
            change_pct = ((price - prev_close) / prev_close) * 100.0

        volume = _to_int(meta.get("regularMarketVolume"))
        turnover = float(volume) * (price / 100.0) if volume is not None and volume > 0 else None
        market_time = _to_paris_dt(meta.get("regularMarketTime"))
        stale_days = business_days_since_trade(market_time)
        return MarketQuote(
            ticker=entry.ticker,
            symbol=entry.yahoo_symbol,
            clean_price=price,
            previous_close=prev_close,
            change_pct=change_pct,
            day_high=_to_float(meta.get("regularMarketDayHigh")),
            day_low=_to_float(meta.get("regularMarketDayLow")),
            volume=volume,
            turnover_eur=turnover,
            avg_volume_5d=None,
            avg_turnover_5d=None,
            trades_5d=None,
            active_sessions_5d=None,
            sessions_5d_count=None,
            last_active_trade_date=None,
            bid=None,
            ask=None,
            bid_size=None,
            ask_size=None,
            spread_bps=None,
            market_time=market_time,
            stale_business_days=stale_days,
            price_freshness=classify_price_freshness(stale_days, is_live=True, has_price=True),
            liquidity_tier=classify_liquidity(volume, turnover),
            source=SOURCE_EURONEXT_LIVE,
            is_live=True,
        )
    except Exception:
        return None


def _fallback_reference_quote(entry: OatCatalogEntry) -> MarketQuote:
    has_ref = entry.ref_price is not None and entry.ref_price > 0
    return MarketQuote(
        ticker=entry.ticker,
        symbol=entry.yahoo_symbol,
        clean_price=entry.ref_price if has_ref else None,
        previous_close=None,
        change_pct=None,
        day_high=None,
        day_low=None,
        volume=None,
        turnover_eur=None,
        avg_volume_5d=None,
        avg_turnover_5d=None,
        trades_5d=None,
        active_sessions_5d=None,
        sessions_5d_count=None,
        last_active_trade_date=None,
        bid=None,
        ask=None,
        bid_size=None,
        ask_size=None,
        spread_bps=None,
        market_time=None,
        stale_business_days=None,
        price_freshness=classify_price_freshness(None, is_live=False, has_price=has_ref),
        liquidity_tier="Sin datos",
        source=SOURCE_REFERENCE_MD if has_ref else SOURCE_UNAVAILABLE,
        is_live=False,
    )


def _fetch_yahoo_quotes(
    entry_list: list[OatCatalogEntry],
    timeout: float = 10.0,
) -> dict[str, MarketQuote]:
    """Fetch Yahoo Finance `.PA` quotes via v7 batch with pooled v8 fallback."""
    quotes: dict[str, MarketQuote] = {}
    with _make_pooled_session(pool_size=6) as session:
        try:
            quotes.update(_fetch_v7_batch(session, entry_list, timeout=timeout))
        except Exception:
            pass

        missing = [e for e in entry_list if e.ticker not in quotes]
        if missing:
            with ThreadPoolExecutor(max_workers=min(6, len(missing))) as pool:
                futures = {pool.submit(_fetch_v8_single, e, timeout): e for e in missing}
                for fut in as_completed(futures):
                    entry = futures[fut]
                    try:
                        q = fut.result()
                        if q is not None:
                            quotes[entry.ticker] = q
                    except Exception:
                        pass
    return quotes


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
