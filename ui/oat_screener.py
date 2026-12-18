"""Interactive OAT screener and YTM vs. Modified Duration map."""

from __future__ import annotations

import math

import streamlit as st

from core.oat_analyzer import CurveFit, OatSnapshot, snapshots_to_dataframe
from ui.oat_charts import LIQUIDITY_COLORS, LIQUIDITY_ORDER, build_ytm_vs_duration_chart

_DEFAULT_MIN_VOL = 6_000
_VOLUME_SLIDER_STEPS: tuple[int, ...] = (
    0,
    500,
    1_000,
    2_000,
    3_000,
    4_000,
    5_000,
    6_000,
    8_000,
    10_000,
    15_000,
    20_000,
    30_000,
    50_000,
    75_000,
    100_000,
    150_000,
    200_000,
    300_000,
    500_000,
)

_TABLE_FORMAT: dict[str, str] = {
    "Precio Limpio (%)": "{:.2f}%",
    "Precio Sucio (%)": "{:.2f}%",
    "YTM (%)": "{:.3f}%",
    "Duración Mod.": "{:.2f}",
    "Convexidad": "{:.1f}",
    "Vol. Medio 5d (€ nom.)": "€{:,.0f}",
    "Cruces 5d": "{:.0f}",
}


def _build_volume_slider_options(max_vol: float) -> list[int]:
    """Build non-linear EUR volume stops up to the universe maximum (at least €6,000)."""
    target_max = max(float(_DEFAULT_MIN_VOL), max_vol)
    options = [step for step in _VOLUME_SLIDER_STEPS if step < target_max]
    next_step = next((step for step in _VOLUME_SLIDER_STEPS if step >= target_max), None)
    if next_step is not None:
        options.append(next_step)
    else:
        options.append(int(math.ceil(target_max / 100_000.0) * 100_000))
    return options


@st.fragment
def render_ytm_duration_tab(
    snapshots: list[OatSnapshot],
    curve_fit: CurveFit,
) -> None:
    """Render the YTM vs. Modified Duration map and interactive DEGIRO OAT table."""
    valid_all = [s for s in snapshots if s.metrics is not None]
    if not valid_all:
        st.warning("No hay cotizaciones disponibles para calcular el universo OAT.")
        return

    max_dur_ceil = float(int(max(s.metrics.modified_duration for s in valid_all)) + 1)
    default_max_dur = min(12.0, max_dur_ceil)

    max_vol = max((s.quote.avg_volume_5d or 0.0) for s in valid_all)
    vol_options = _build_volume_slider_options(max_vol)

    if "oat_filter_min_vol" not in st.session_state:
        st.session_state["oat_filter_min_vol"] = _DEFAULT_MIN_VOL
    elif st.session_state["oat_filter_min_vol"] not in vol_options:
        current = st.session_state["oat_filter_min_vol"]
        st.session_state["oat_filter_min_vol"] = min(vol_options, key=lambda v: abs(v - current))

    with st.container(border=True):
        col_vol, col_dur = st.columns(2, gap="large")
        with col_vol:
            min_vol_5d = st.select_slider(
                "Liquidez mínima (Vol. medio 5d €)",
                options=vol_options,
                format_func=lambda v: f"€{v:,}",
                key="oat_filter_min_vol",
                help="Filtra emisiones con un volumen medio diario en las últimas 5 sesiones de Euronext París igual o superior al importe elegido.",
            )
        with col_dur:
            dur_range = st.slider(
                "Rango de Duración Modificada",
                min_value=0.0,
                max_value=max_dur_ceil,
                value=(0.0, default_max_dur),
                step=0.5,
                key="oat_filter_duration",
            )

    filtered = [
        s
        for s in valid_all
        if (min_vol_5d == 0 or (s.quote.avg_volume_5d or 0.0) >= float(min_vol_5d))
        and dur_range[0] <= s.metrics.modified_duration <= dur_range[1]
    ]

    if not filtered:
        st.info("Ningún OAT cumple los filtros actuales. Amplía el rango de duración o reduce la liquidez mínima.")
        return

    stale_items = [s for s in filtered if s.quote.is_stale]
    if stale_items:
        stale_names = ", ".join(
            f"{s.entry.short_label} {s.quote.price_freshness.replace('Desfasado ', '')}"
            for s in stale_items[:5]
        )
        suffix = f" y {len(stale_items) - 5} más" if len(stale_items) > 5 else ""
        st.warning(
            f"**Aviso de frescura del precio:** {len(stale_items)} emisión(es) llevan más de "
            f"2 días hábiles sin cruzar en Euronext París ({stale_names}{suffix}). "
            "Su último precio de cierre y su YTM calculada pueden estar desfasados respecto a la curva actual."
        )

    poly_deg = (len(curve_fit[0]) - 1) if curve_fit[0] else (3 if len(valid_all) >= 7 else 2)
    chart_help = (
        f"**Curva discontinua:** ajuste polinómico de grado {poly_deg} sobre todo el universo "
        f"de **{len(valid_all)} OATs** (no varía con los filtros).\n\n"
        "**Liquidez (Euronext París, últimas 5 sesiones):**\n"
        "- 🟢 **Alta:** ≥ €10,000/día y ≥ 3/5 sesiones activas\n"
        "- 🟠 **Media:** ≥ €2,000/día y ≥ 1/5 sesiones activas\n"
        "- 🔴 **Baja:** < €2,000/día\n\n"
        "**Tamaño de burbuja:** proporcional al volumen medio diario 5d."
    )

    present_tiers = {s.quote.liquidity_tier for s in filtered}
    legend_items: list[str] = []
    if curve_fit[0]:
        legend_items.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:16px;'>"
            "<span style='display:inline-block;width:22px;border-top:2px dashed rgba(148,163,184,0.85);'></span>"
            "Curva OAT</span>"
        )
    for tier in LIQUIDITY_ORDER:
        if tier not in present_tiers:
            continue
        color = LIQUIDITY_COLORS.get(tier, "#2563EB")
        legend_items.append(
            "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:16px;'>"
            f"<span style='display:inline-block;width:11px;height:11px;border-radius:50%;"
            f"background:{color};border:1.5px solid #FFFFFF;'></span>"
            f"Liquidez {tier}</span>"
        )

    st.markdown(
        f"<div style='display:inline-flex;align-items:center;flex-wrap:wrap;font-size:0.86rem;padding-left:20px;'>"
        f"{''.join(legend_items)}</div>",
        unsafe_allow_html=True,
        help=chart_help,
        width="content",
    )

    st.plotly_chart(
        build_ytm_vs_duration_chart(
            filtered,
            curve_fit=curve_fit,
            universe_size=len(valid_all),
        ),
        width="stretch",
        config={
            "modeBarButtonsToRemove": [
                "zoom2d",
                "pan2d",
                "zoomIn2d",
                "zoomOut2d",
                "autoScale2d",
                "resetScale2d",
            ]
        },
    )

    st.markdown(f"#### Tabla Comparativa de OATs Filtrados ({len(filtered)} emisiones)")

    view_df = snapshots_to_dataframe(filtered).sort_values(by="Duración Mod.", ascending=True)
    st.dataframe(
        view_df.style.format(_TABLE_FORMAT, na_rep="—"),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        label="⬇️ Descargar tabla completa de OATs (CSV)",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="oats_degiro_euronext.csv",
        mime="text/csv",
    )
