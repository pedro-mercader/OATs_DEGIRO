"""Interactive OAT screener and YTM vs. Modified Duration map."""

from __future__ import annotations

import math

import streamlit as st

from core.oat_analyzer import OatSnapshot, snapshots_to_dataframe
from ui.oat_charts import build_ytm_vs_duration_chart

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
    curve_fit: tuple[tuple[float, ...] | None, float | None, float | None] | None = None,
) -> None:
    """Render the YTM vs. Modified Duration map and interactive DEGIRO OAT table."""
    valid_all = [s for s in snapshots if s.analysis is not None]
    if not valid_all:
        st.warning("No hay cotizaciones disponibles para calcular el universo OAT.")
        return

    max_dur = max(s.analysis.metrics.modified_duration for s in valid_all)
    max_dur_ceil = float(int(max_dur) + 1)
    default_max_dur = min(12.0, max_dur_ceil)

    max_vol = max((s.quote.primary_volume or 0.0) for s in valid_all)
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

    filtered: list[OatSnapshot] = []
    for s in valid_all:
        vol_5d = s.quote.primary_volume or 0.0
        if min_vol_5d > 0 and vol_5d < float(min_vol_5d):
            continue

        d_mod = s.analysis.metrics.modified_duration
        if not (dur_range[0] <= d_mod <= dur_range[1]):
            continue

        filtered.append(s)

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

    st.plotly_chart(
        build_ytm_vs_duration_chart(
            filtered,
            show_curve=True,
            show_labels=True,
            curve_reference=valid_all,
            curve_fit=curve_fit,
        ),
        width="stretch",
        config={"modeBarButtonsToRemove": ["zoom2d", "pan2d"]},
    )

    poly_deg = (
        len(curve_fit[0]) - 1
        if (curve_fit is not None and curve_fit[0])
        else (3 if len(valid_all) >= 7 else 2)
    )
    st.caption(
        f"**Curva discontinua:** ajuste polinómico de grado {poly_deg} sobre todo el universo de "
        f"**{len(valid_all)} OATs** (no varía con los filtros) · "
        "**Liquidez (Euronext París, 5 sesiones):** "
        "🟢 Alta (≥ €10,000/d y ≥ 3/5 ses.) · "
        "🟠 Media (≥ €2,000/d y ≥ 1/5 ses.) · "
        "🔴 Baja (< €2,000/d) · "
        "Tamaño de burbuja = volumen medio diario 5d."
    )

    st.markdown(f"#### Tabla Comparativa de OATs Filtrados ({len(filtered)} emisiones)")

    df = snapshots_to_dataframe(filtered)
    display_cols = [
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

    view_df = df[display_cols].sort_values(by="Duración Mod.", ascending=True)

    fmt: dict[str, str] = {
        "Precio Limpio (%)": "{:.2f}%",
        "Precio Sucio (%)": "{:.2f}%",
        "YTM (%)": "{:.3f}%",
        "Duración Mod.": "{:.2f}",
        "Convexidad": "{:.1f}",
        "Vol. Medio 5d (€ nom.)": "€{:,.0f}",
        "Cruces 5d": "{:.0f}",
    }

    st.dataframe(
        view_df.style.format(fmt, na_rep="—"),
        width="stretch",
        hide_index=True,
    )

    csv_bytes = view_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar tabla completa de OATs (CSV)",
        data=csv_bytes,
        file_name="oats_degiro_euronext.csv",
        mime="text/csv",
    )
