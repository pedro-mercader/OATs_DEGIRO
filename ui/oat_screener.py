"""Interactive OAT screener and YTM vs. Modified Duration map."""

from __future__ import annotations

import math

import streamlit as st

from core.oat_analyzer import OatSnapshot, snapshots_to_dataframe
from ui.oat_charts import build_ytm_vs_duration_chart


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
    max_vol_ceil = max(6_000, int(math.ceil(max_vol / 1_000.0) * 1_000))

    with st.container(border=True):
        col_sliders, col_opts = st.columns([3.2, 1.2], gap="large")
        with col_sliders:
            min_vol_5d = st.slider(
                "Liquidez mínima (Vol. medio 5d €)",
                min_value=0,
                max_value=max_vol_ceil,
                value=6_000,
                step=500,
                format="€%d",
                key="oat_filter_min_vol",
                help="Filtra emisiones con un volumen medio diario en las últimas 5 sesiones de Euronext París igual o superior al importe elegido.",
            )
            dur_range = st.slider(
                "Rango de Duración Modificada",
                min_value=0.0,
                max_value=max_dur_ceil,
                value=(0.0, default_max_dur),
                step=0.5,
                key="oat_filter_duration",
            )
        with col_opts:
            include_linker = st.checkbox(
                "Incluir OAT€i (real)",
                value=False,
                key="oat_include_linker",
                help=(
                    "La emisión OATEI 0.60% 25JUL34 está indexada a la inflación europea: "
                    "su TIR calculada es una TIR REAL (sin inflación futura), por lo que "
                    "no es directamente comparable con la TIR nominal del resto de OATs."
                ),
            )
            show_curve = st.checkbox("Mostrar curva OAT", value=True, key="oat_show_curve")
            show_labels = st.checkbox("Mostrar etiquetas", value=True, key="oat_show_labels")
            hide_stale = st.checkbox(
                "Ocultar desfasados (>2d)",
                value=False,
                key="oat_hide_stale",
                help="Excluye emisiones cuyo último cruce en Euronext tiene más de 2 días hábiles de antigüedad.",
            )

    filtered: list[OatSnapshot] = []
    for s in valid_all:
        if s.entry.is_inflation_linked and not include_linker:
            continue

        vol_5d = s.quote.primary_volume or 0.0
        if min_vol_5d > 0 and vol_5d < float(min_vol_5d):
            continue

        if hide_stale and s.quote.is_stale:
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
            show_curve=show_curve,
            show_labels=show_labels,
            curve_reference=valid_all,
            curve_fit=curve_fit,
        ),
        width="stretch",
    )

    if include_linker and any(s.entry.is_inflation_linked for s in filtered):
        st.caption(
            "Nota sobre **OAT€i (rombo)**: su YTM refleja rentabilidad *real* (antes de la revalorización "
            "del principal por el IPC de la Eurozona), por lo que aparece por debajo de la curva nominal."
        )

    st.markdown(f"#### Tabla Comparativa de OATs Filtrados ({len(filtered)} emisiones)")

    df = snapshots_to_dataframe(filtered)
    display_cols = [
        "Emisión",
        "Ticker",
        "Cupón (%)",
        "Vencimiento",
        "Precio Limpio (%)",
        "Precio Sucio (%)",
        "YTM (%)",
        "Duración Mod.",
        "Convexidad",
        "Vol. Medio 5d (€ nom.)",
        "Sesiones 5d",
        "Cruces 5d",
        "Últ. Cruce",
    ]
    if df["Horquilla (bps)"].notna().any():
        display_cols.insert(-1, "Horquilla (bps)")

    view_df = df[display_cols].sort_values(by="Duración Mod.", ascending=True)

    fmt: dict[str, str] = {
        "Cupón (%)": "{:.2f}%",
        "Precio Limpio (%)": "{:.2f}%",
        "Precio Sucio (%)": "{:.2f}%",
        "YTM (%)": "{:.3f}%",
        "Duración Mod.": "{:.2f}",
        "Convexidad": "{:.1f}",
        "Vol. Medio 5d (€ nom.)": "€{:,.0f}",
        "Cruces 5d": "{:.0f}",
        "Horquilla (bps)": "{:.1f}",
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
