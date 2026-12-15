"""Obligations assimilables du Trésor (OAT) disponibles en DEGIRO — YTM vs. Modified Duration App."""

from __future__ import annotations

from datetime import date

import streamlit as st

from core.market_data import MarketQuote, fetch_euronext_oat_quotes
from core.oat_analyzer import OatSnapshot, analyze_oat_universe, fit_curve_coeffs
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


@st.cache_data(show_spinner=False)
def _load_cached_catalog(mtime_ns: int) -> list[OatCatalogEntry]:
    del mtime_ns  # invalidates cache automatically when the markdown file changes
    return load_oat_catalog()


@st.cache_data(ttl=300, show_spinner="Leyendo cotizaciones y volumen 5d desde Euronext París...")
def _load_cached_universe(
    mtime_ns: int,
    settlement_iso: str,
) -> tuple[
    list[OatCatalogEntry],
    dict[str, MarketQuote],
    list[OatSnapshot],
    tuple[tuple[float, ...] | None, float | None, float | None],
]:
    """Fetch Euronext quotes + analyze all OATs + fit curve once per 5 minutes."""
    catalog = _load_cached_catalog(mtime_ns)
    quotes = fetch_euronext_oat_quotes(catalog)
    settlement_date = date.fromisoformat(settlement_iso)
    snapshots = analyze_oat_universe(
        entries=catalog,
        quotes=quotes,
        settlement_date=settlement_date,
    )
    curve_fit = fit_curve_coeffs(snapshots)
    return catalog, quotes, snapshots, curve_fit


def main() -> None:
    try:
        mtime_ns = DEFAULT_CATALOG_PATH.stat().st_mtime_ns
    except Exception as exc:
        st.title("Obligations assimilables du Trésor (OAT) disponibles en DEGIRO")
        st.error(f"No se pudo cargar `listado_de_oat_disponibles_en_degiro.md`: `{exc}`")
        st.stop()

    settlement_date = default_euronext_settlement_date()
    catalog, quotes, snapshots, curve_fit = _load_cached_universe(
        mtime_ns,
        settlement_date.isoformat(),
    )

    live_count = sum(1 for q in quotes.values() if q.is_live)
    latest_times = [q.market_time for q in quotes.values() if q.market_time is not None]
    if latest_times:
        latest_dt = max(latest_times)
        latest_str = (
            latest_dt.strftime("%Y-%m-%d %H:%M CET")
            if (latest_dt.hour or latest_dt.minute)
            else latest_dt.strftime("%Y-%m-%d (cierre Euronext)")
        )
    else:
        latest_str = "Modo referencia offline (MD)"

    col_title, col_refresh = st.columns([6, 1.2])
    with col_title:
        st.markdown("## Obligations assimilables du Trésor (OAT) disponibles en DEGIRO")
    with col_refresh:
        st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Actualizar", width="stretch"):
            _load_cached_universe.clear()
            st.rerun()

    st.caption(
        f"**{len(catalog)} emisiones OAT** cargadas desde `listado_de_oat_disponibles_en_degiro.md` · "
        f"Cotizaciones Euronext París: **{live_count}/{len(catalog)}** · "
        f"Última actualización de mercado: **{latest_str}** · "
        f"Liquidación T+2: **{settlement_date.isoformat()}**"
    )

    render_ytm_duration_tab(snapshots, curve_fit=curve_fit)


if __name__ == "__main__":
    main()
