"""Obligations assimilables du Trésor (OAT) disponibles en DEGIRO — YTM vs. Modified Duration App."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import threading
import time
from typing import Optional

import streamlit as st

from core.market_data import (
    MarketQuote,
    euronext_cache_ttl_seconds,
    fetch_euronext_oat_quotes,
)
from core.oat_analyzer import CurveFit, OatSnapshot, analyze_oat_universe
from core.oat_catalog import (
    DEFAULT_CATALOG_PATH,
    OatCatalogEntry,
    default_euronext_settlement_date,
    load_oat_catalog,
)
from ui.oat_screener import render_ytm_duration_tab

st.set_page_config(
    page_title="Obligations assimilables du Trésor (OAT) disponibles en DEGIRO",
    page_icon="🇫🇷",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

_OFFLINE_RETRY_SECONDS = 60.0


@dataclass
class _UniverseCacheEntry:
    mtime_ns: int
    settlement_iso: str
    fetched_at: float
    catalog: list[OatCatalogEntry]
    quotes: dict[str, MarketQuote]
    snapshots: list[OatSnapshot]
    curve_fit: CurveFit
    live_count: int


@st.cache_resource
def _get_universe_store() -> dict[str, object]:
    """Process-wide lock + last known universe snapshot for market-aware & stale-on-error caching."""
    return {"lock": threading.Lock(), "entry": None}


@st.cache_data(show_spinner=False)
def _load_cached_catalog(mtime_ns: int) -> list[OatCatalogEntry]:
    del mtime_ns  # invalidates cache automatically when the markdown file changes
    return load_oat_catalog()


def _load_universe(
    mtime_ns: int,
    settlement_date: date,
    force_refresh: bool = False,
) -> tuple[
    list[OatCatalogEntry],
    dict[str, MarketQuote],
    list[OatSnapshot],
    CurveFit,
]:
    """Fetch Euronext quotes with market-aware TTL and per-ISIN stale-on-error fallback."""
    store = _get_universe_store()
    lock: threading.Lock = store["lock"]  # type: ignore[assignment]
    settlement_iso = settlement_date.isoformat()

    with lock:
        cached: Optional[_UniverseCacheEntry] = store["entry"]  # type: ignore[assignment]
        if (
            not force_refresh
            and cached is not None
            and cached.mtime_ns == mtime_ns
            and cached.settlement_iso == settlement_iso
        ):
            ttl = (
                _OFFLINE_RETRY_SECONDS
                if cached.live_count == 0
                else float(euronext_cache_ttl_seconds())
            )
            if (time.monotonic() - cached.fetched_at) < ttl:
                return cached.catalog, cached.quotes, cached.snapshots, cached.curve_fit

        previous_quotes = cached.quotes if cached is not None else None
        catalog = _load_cached_catalog(mtime_ns)
        with st.spinner("Leyendo cotizaciones y volumen 5d desde Euronext París..."):
            quotes = fetch_euronext_oat_quotes(catalog, previous_quotes=previous_quotes)
            snapshots, curve_fit = analyze_oat_universe(
                entries=catalog,
                quotes=quotes,
                settlement_date=settlement_date,
            )

        live_count = sum(1 for q in quotes.values() if q.is_live)
        store["entry"] = _UniverseCacheEntry(
            mtime_ns=mtime_ns,
            settlement_iso=settlement_iso,
            fetched_at=time.monotonic(),
            catalog=catalog,
            quotes=quotes,
            snapshots=snapshots,
            curve_fit=curve_fit,
            live_count=live_count,
        )
        return catalog, quotes, snapshots, curve_fit


def main() -> None:
    try:
        mtime_ns = DEFAULT_CATALOG_PATH.stat().st_mtime_ns
    except Exception as exc:
        st.title("Obligations assimilables du Trésor (OAT) disponibles en DEGIRO")
        st.error(f"No se pudo cargar `listado_de_oat_disponibles_en_degiro.md`: `{exc}`")
        st.stop()

    force_refresh = bool(st.session_state.pop("_oat_force_refresh", False))
    settlement_date = default_euronext_settlement_date()
    catalog, quotes, snapshots, curve_fit = _load_universe(
        mtime_ns,
        settlement_date,
        force_refresh=force_refresh,
    )

    live_count = sum(1 for q in quotes.values() if q.is_live)
    latest_times = [q.market_time for q in quotes.values() if q.market_time is not None]
    if latest_times:
        latest_dt = max(latest_times)
        latest_str = latest_dt.strftime("%Y-%m-%d (cierre Euronext)")
    else:
        latest_str = "Modo referencia offline (MD)"

    col_title, col_refresh = st.columns([6, 1.2], vertical_alignment="center")
    with col_title:
        st.markdown("## Obligations assimilables du Trésor (OAT) disponibles en DEGIRO")
    with col_refresh:
        if st.button("🔄 Actualizar", width="stretch"):
            st.session_state["_oat_force_refresh"] = True
            st.rerun()

    st.caption(
        f"Cotizaciones Euronext París: **{live_count}/{len(catalog)}** · "
        f"Última actualización de mercado: **{latest_str}** · "
        f"Liquidación T+2: **{settlement_date.isoformat()}**"
    )

    render_ytm_duration_tab(snapshots, curve_fit=curve_fit)


if __name__ == "__main__":
    main()
