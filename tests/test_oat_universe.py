"""Unit tests for DEGIRO OAT catalog parsing, Euronext market data parsing, and universe analytics."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from core.market_data import (
    MarketQuote,
    SOURCE_EURONEXT_LIVE,
    SOURCE_REFERENCE_MD,
    _build_quote_from_v7_item,
    _fallback_reference_quote,
    _parse_euronext_history_csv,
    business_days_since_trade,
    classify_liquidity,
    classify_price_freshness,
)
from core.oat_analyzer import (
    analyze_oat_universe,
    fit_ytm_vs_duration_curve,
    snapshots_to_dataframe,
)
from core.oat_catalog import (
    default_euronext_settlement_date,
    load_oat_catalog,
)


def test_load_degiro_oat_catalog_parses_all_25_entries() -> None:
    catalog = load_oat_catalog()
    assert len(catalog) == 25

    tickers = {e.ticker for e in catalog}
    assert "ETAPR" in tickers
    assert "ETAHZ" in tickers
    assert "FR001400QMF9" in tickers
    assert "FR001400NEF3" in tickers
    assert "ETAQA" in tickers

    # Exactly one inflation-linked OAT€i
    linkers = [e for e in catalog if e.is_inflation_linked]
    assert len(linkers) == 1
    assert linkers[0].ticker == "ETAQA"
    assert linkers[0].coupon_rate == pytest.approx(0.60)
    assert linkers[0].maturity_date == date(2034, 7, 25)
    assert linkers[0].ref_price is None

    # Check ISIN detection for all 25 entries and Yahoo .PA symbol mapping
    assert all(e.isin is not None and e.isin.startswith("FR") for e in catalog)
    qmf = next(e for e in catalog if e.ticker == "FR001400QMF9")
    assert qmf.isin == "FR001400QMF9"
    assert qmf.yahoo_symbol == "FR001400QMF9.PA"
    assert qmf.ref_price == pytest.approx(91.73)


def test_default_euronext_settlement_date_skips_weekends() -> None:
    # Friday 2026-12-11 -> T+2 business days = Tuesday 2026-12-15
    assert default_euronext_settlement_date(date(2026, 12, 11)) == date(2026, 12, 15)
    # Sunday 2026-12-13 -> T+2 business days = Tuesday 2026-12-15
    assert default_euronext_settlement_date(date(2026, 12, 13)) == date(2026, 12, 15)
    # Monday 2026-12-14 -> T+2 business days = Wednesday 2026-12-16
    assert default_euronext_settlement_date(date(2026, 12, 14)) == date(2026, 12, 16)


def test_classify_liquidity_tiers() -> None:
    assert classify_liquidity(None) == "Sin datos"
    assert classify_liquidity(0) == "Sin datos"
    assert classify_liquidity(500, 450.0) == "Baja"
    assert classify_liquidity(5_000, 4_200.0) == "Media"
    assert classify_liquidity(25_000, 22_000.0) == "Alta"
    # 5-session classification
    assert classify_liquidity(None, avg_volume_5d=21_716.0, active_sessions_5d=4) == "Alta"
    assert classify_liquidity(None, avg_volume_5d=20_800.0, active_sessions_5d=1) == "Media"
    assert classify_liquidity(None, avg_volume_5d=5_424.0, active_sessions_5d=2) == "Media"
    assert classify_liquidity(None, avg_volume_5d=0.0, active_sessions_5d=0) == "Baja"


def test_parse_euronext_history_csv_computes_5d_metrics_and_true_last_trade() -> None:
    sample_csv = (
        '\ufeff"Historical Data"\n'
        '"From 2026-11-25 to 2026-12-13"\n'
        "FR0010773192\n"
        'Date;Open;High;Low;Last;Close;"Number of Shares";"Number of Trades";Turnover;vwap\n'
        "11/12/2026;97.45;97.45;97.45;97.45;97.45;0;0;0;0.0000\n"
        "10/12/2026;97.22;97.44;97.22;97.44;97.44;1050;1;1023;97.4400\n"
        "09/12/2026;97.45;97.89;97.01;97.89;97.89;19630;4;19084;97.2176\n"
        "08/12/2026;97.48;97.89;97.48;97.89;97.89;67848;7;66313;97.7370\n"
        "07/12/2026;97.11;97.50;97.11;97.50;97.50;20050;4;19547;97.4930\n"
        "04/12/2026;97.00;97.00;96.10;97.00;97.00;31485;8;30536;96.9862\n"
    )
    hist = _parse_euronext_history_csv(sample_csv, window_sessions=5)
    assert hist is not None
    assert hist.sessions_count == 5
    assert hist.active_sessions_5d == 4
    assert hist.trades_5d == 16
    assert hist.avg_volume_5d == pytest.approx((0 + 1050 + 19630 + 67848 + 20050) / 5.0)
    assert hist.avg_turnover_5d == pytest.approx((0 + 1023 + 19084 + 66313 + 19547) / 5.0)
    assert hist.last_close == pytest.approx(97.45)
    assert hist.last_active_trade_date == date(2026, 12, 10)


def test_price_freshness_business_days_and_classification() -> None:
    # Sunday 2026-12-13 checking Friday 2026-12-11 trade -> 0 business days (Actualizado)
    sunday = datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc)
    friday_trade = datetime(2026, 12, 11, 15, 30, tzinfo=timezone.utc)
    assert business_days_since_trade(friday_trade, now=sunday) == 0
    assert classify_price_freshness(0, is_live=True) == "Actualizado"

    # Wednesday 2026-12-09 trade checked on Sunday -> 2 business days (Thu, Fri) -> Reciente (2d)
    wed_trade = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    assert business_days_since_trade(wed_trade, now=sunday) == 2
    assert classify_price_freshness(2, is_live=True) == "Reciente (2d)"

    # Monday 2026-12-07 trade checked on Friday 2026-12-11 -> 4 business days -> Desfasado (4d)
    friday_now = datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc)
    mon_trade = datetime(2026, 12, 7, 11, 0, tzinfo=timezone.utc)
    assert business_days_since_trade(mon_trade, now=friday_now) == 4
    assert classify_price_freshness(4, is_live=True) == "Desfasado (4d)"
    assert classify_price_freshness(20, is_live=True, exceeded_lookback=True) == "Desfasado (>20d)"

    # Offline reference fallback
    assert classify_price_freshness(None, is_live=False, has_price=True) == "Referencia (MD)"
    assert classify_price_freshness(None, is_live=False, has_price=False) == "Sin datos"


def test_build_quote_from_v7_item_computes_turnover_and_spread() -> None:
    item = {
        "symbol": "ETAHZ.PA",
        "regularMarketPrice": 97.45,
        "regularMarketPreviousClose": 97.44,
        "regularMarketVolume": 18_000,
        "bid": 97.40,
        "ask": 97.50,
        "bidSize": 5000,
        "askSize": 5000,
        "regularMarketTime": 1796976014,
    }
    q = _build_quote_from_v7_item("ETAHZ", item)
    assert q.is_live is True
    assert q.source == SOURCE_EURONEXT_LIVE
    assert q.clean_price == pytest.approx(97.45)
    assert q.volume == 18_000
    assert q.turnover_eur == pytest.approx(18_000 * 0.9745)
    assert q.liquidity_tier == "Alta"
    assert q.spread_bps == pytest.approx(((97.50 - 97.40) / 97.45) * 10_000.0, rel=1e-6)
    assert q.market_time is not None


def test_analyze_oat_universe_offline_reference_and_curve_fit() -> None:
    catalog = load_oat_catalog()
    quotes: dict[str, MarketQuote] = {e.ticker: _fallback_reference_quote(e) for e in catalog}
    # Give ETAQA a synthetic live quote to test linker handling
    quotes["ETAQA"] = MarketQuote(
        ticker="ETAQA",
        symbol="ETAQA.PA",
        clean_price=87.22,
        previous_close=87.20,
        change_pct=0.02,
        day_high=87.22,
        day_low=87.22,
        volume=40_572,
        turnover_eur=40_572 * 0.8722,
        avg_volume_5d=12_000.0,
        avg_turnover_5d=10_466.4,
        trades_5d=8,
        active_sessions_5d=4,
        sessions_5d_count=5,
        last_active_trade_date=date(2026, 12, 11),
        bid=None,
        ask=None,
        bid_size=None,
        ask_size=None,
        spread_bps=None,
        market_time=datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc),
        stale_business_days=0,
        price_freshness="Actualizado",
        liquidity_tier="Alta",
        source=SOURCE_EURONEXT_LIVE,
        is_live=True,
    )

    snapshots = analyze_oat_universe(
        entries=catalog,
        quotes=quotes,
        settlement_date=date(2026, 12, 15),
        face_value=1000.0,
    )
    assert len(snapshots) == 25
    assert all(s.analysis is not None for s in snapshots)

    # Nominal OATs should have curve_spread_bps; OAT€i should not
    linker_snap = next(s for s in snapshots if s.entry.ticker == "ETAQA")
    assert linker_snap.curve_spread_bps is None

    nom_snaps = [s for s in snapshots if not s.entry.is_inflation_linked]
    assert all(s.curve_spread_bps is not None for s in nom_snaps)

    # Smooth curve fit returns monotonic grid of Modified Duration
    x_grid, y_grid = fit_ytm_vs_duration_curve(snapshots)
    assert len(x_grid) == 80
    assert len(y_grid) == 80
    assert x_grid[0] < x_grid[-1]

    # DataFrame export has expected columns
    df = snapshots_to_dataframe(snapshots)
    assert len(df) == 25
    assert {"Emisión", "Ticker", "YTM (%)", "Duración Mod.", "Vol. Medio 5d (€ nom.)", "Últ. Cruce"}.issubset(
        df.columns
    )
    assert quotes["ETAPR"].source == SOURCE_REFERENCE_MD
