"""Unit tests for DEGIRO OAT catalog parsing, Euronext market data parsing, and universe analytics."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from core.market_data import (
    EuronextHistory5D,
    MarketQuote,
    SOURCE_EURONEXT_LIVE,
    SOURCE_REFERENCE_MD,
    _fallback_reference_quote,
    _merge_euronext_5d,
    _parse_euronext_history_csv,
    business_days_since_date,
    classify_liquidity,
    classify_price_freshness,
)
from core.oat_analyzer import (
    analyze_oat_universe,
    evaluate_curve_from_coeffs,
    snapshots_to_dataframe,
)
from core.oat_catalog import (
    default_euronext_settlement_date,
    load_oat_catalog,
)


def test_load_degiro_oat_catalog_parses_all_24_entries() -> None:
    catalog = load_oat_catalog()
    assert len(catalog) == 24

    tickers = {e.ticker for e in catalog}
    assert "ETAPR" in tickers
    assert "ETAHZ" in tickers
    assert "FR001400QMF9" in tickers
    assert "FR001400NEF3" in tickers
    assert "ETAQA" not in tickers

    assert all(e.isin is not None and e.isin.startswith("FR") for e in catalog)
    qmf = next(e for e in catalog if e.ticker == "FR001400QMF9")
    assert qmf.isin == "FR001400QMF9"
    assert qmf.ref_price == pytest.approx(91.73)


def test_default_euronext_settlement_date_skips_weekends() -> None:
    assert default_euronext_settlement_date(date(2026, 12, 11)) == date(2026, 12, 15)
    assert default_euronext_settlement_date(date(2026, 12, 13)) == date(2026, 12, 15)
    assert default_euronext_settlement_date(date(2026, 12, 14)) == date(2026, 12, 16)


def test_classify_liquidity_tiers() -> None:
    assert classify_liquidity(None) == "Sin datos"
    assert classify_liquidity(21_716.0, active_sessions_5d=4) == "Alta"
    assert classify_liquidity(20_800.0, active_sessions_5d=1) == "Media"
    assert classify_liquidity(5_424.0, active_sessions_5d=2) == "Media"
    assert classify_liquidity(500.0, active_sessions_5d=2) == "Baja"
    assert classify_liquidity(0.0, active_sessions_5d=0) == "Baja"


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
    sunday = datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc)
    assert business_days_since_date(date(2026, 12, 11), now=sunday) == 0
    assert classify_price_freshness(0, is_live=True) == "Actualizado"

    assert business_days_since_date(date(2026, 12, 9), now=sunday) == 2
    assert classify_price_freshness(2, is_live=True) == "Reciente (2d)"

    friday_now = datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc)
    assert business_days_since_date(date(2026, 12, 7), now=friday_now) == 4
    assert classify_price_freshness(4, is_live=True) == "Desfasado (4d)"
    assert classify_price_freshness(20, is_live=True, exceeded_lookback=True) == "Desfasado (>20d)"

    assert classify_price_freshness(None, is_live=False, has_price=True) == "Referencia (MD)"
    assert classify_price_freshness(None, is_live=False, has_price=False) == "Sin datos"


def test_analyze_oat_universe_offline_reference_and_curve_fit() -> None:
    catalog = load_oat_catalog()
    quotes: dict[str, MarketQuote] = {e.ticker: _fallback_reference_quote(e) for e in catalog}

    snapshots, curve_fit = analyze_oat_universe(
        entries=catalog,
        quotes=quotes,
        settlement_date=date(2026, 12, 15),
        face_value=1000.0,
    )
    assert len(snapshots) == 24
    assert all(s.metrics is not None for s in snapshots)
    assert all(s.curve_spread_bps is not None for s in snapshots)
    assert curve_fit[0] is not None and len(curve_fit[0]) == 4  # degree 3 polynomial

    durs = [s.metrics.modified_duration for s in snapshots if s.metrics is not None]
    x_grid, y_grid = evaluate_curve_from_coeffs(curve_fit, min(durs), max(durs))
    assert len(x_grid) == 80
    assert len(y_grid) == 80
    assert x_grid[0] < x_grid[-1]

    df = snapshots_to_dataframe(snapshots)
    assert len(df) == 24
    assert list(df.columns) == [
        "Emisión",
        "Ticker",
        "Precio Limpio (%)",
        "Precio Sucio (%)",
        "YTM (%)",
        "Duración Mod.",
        "Convexidad",
        "Vol. Medio 5d (€ nom.)",
        "Sesiones 5d",
        "Cruces 5d",
    ]
    assert quotes["ETAPR"].source == SOURCE_REFERENCE_MD


def test_merge_euronext_5d_prefers_live_close_over_offline_reference() -> None:
    catalog = load_oat_catalog()
    entry = next(e for e in catalog if e.ticker == "ETAHZ")
    base = _fallback_reference_quote(entry)
    assert base.is_live is False
    assert base.clean_price == pytest.approx(entry.ref_price)

    hist = EuronextHistory5D(
        avg_volume_5d=27_768.0,
        avg_turnover_5d=27_154.0,
        trades_5d=13,
        active_sessions_5d=4,
        sessions_count=5,
        last_close=98.12,
        last_active_trade_date=date(2026, 12, 15),
        latest_row_date=date(2026, 12, 15),
    )
    merged = _merge_euronext_5d(base, hist)
    assert merged.is_live is True
    assert merged.source == SOURCE_EURONEXT_LIVE
    assert merged.clean_price == pytest.approx(98.12)
    assert merged.market_time is not None
    assert merged.market_time.date() == date(2026, 12, 15)
    assert merged.liquidity_tier == "Alta"
