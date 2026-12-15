"""Interactive Plotly chart for OAT YTM vs. Modified Duration colored by Euronext liquidity."""

from __future__ import annotations

import math
from typing import Iterable

import plotly.graph_objects as go

from core.oat_analyzer import (
    OatSnapshot,
    evaluate_curve_from_coeffs,
    fit_ytm_vs_duration_curve,
)

LIQUIDITY_COLORS: dict[str, str] = {
    "Alta": "#10B981",      # Emerald
    "Media": "#F59E0B",     # Amber
    "Baja": "#EF4444",      # Red
    "Sin datos": "#94A3B8", # Slate
}

_LIQUIDITY_ORDER: tuple[str, ...] = ("Alta", "Media", "Baja", "Sin datos")


def _volume_marker_size(volume: float | int | None) -> float:
    """Scale Euronext Paris 5d average nominal volume smoothly into a readable marker diameter (px)."""
    if volume is None or volume <= 0:
        return 10.0
    return max(10.0, min(30.0, 4.5 + 4.7 * math.log10(max(float(volume), 10.0))))


def _hover_text(s: OatSnapshot) -> str:
    e = s.entry
    m = s.analysis.metrics
    return (
        f"<b>{e.name}</b> ({e.ticker})<br>"
        f"YTM Anual: <b>{m.ytm_annual_pct:.3f}%</b><br>"
        f"Duración Modificada: <b>{m.modified_duration:.2f}</b> (Plazo: {m.years_to_maturity:.1f}a)<br>"
        f"Convexidad: {m.convexity:.1f}"
    )


def build_ytm_vs_duration_chart(
    snapshots: Iterable[OatSnapshot],
    show_curve: bool = True,
    show_labels: bool = True,
    curve_reference: Iterable[OatSnapshot] | None = None,
    curve_fit: tuple[tuple[float, ...] | None, float | None, float | None] | None = None,
) -> go.Figure:
    """Plot YTM (%) vs. Modified Duration colored by liquidity with bubble size = 5d avg volume."""
    valid = [s for s in snapshots if s.analysis is not None]
    fig = go.Figure()

    if show_curve and valid:
        durs_visible = [s.analysis.metrics.modified_duration for s in valid]
        if curve_fit is not None:
            coeffs, d_min, d_max = curve_fit
            x_curve, y_curve = evaluate_curve_from_coeffs(
                coeffs, d_min, d_max, x_min=min(durs_visible), x_max=max(durs_visible)
            )
        else:
            ref = list(curve_reference) if curve_reference is not None else valid
            x_curve, y_curve = fit_ytm_vs_duration_curve(
                ref,
                x_min=min(durs_visible),
                x_max=max(durs_visible),
            )
        if len(x_curve) > 0:
            fig.add_trace(
                go.Scatter(
                    x=x_curve,
                    y=y_curve,
                    mode="lines",
                    name="Curva OAT Nominal (ajuste)",
                    line=dict(color="rgba(148, 163, 184, 0.7)", width=2, dash="dash"),
                    hovertemplate="Duración Mod.: %{x:.2f}<br>YTM Curva: %{y:.2f}%<extra></extra>",
                )
            )

    grouped: dict[str, list[OatSnapshot]] = {}
    for s in valid:
        grouped.setdefault(s.quote.liquidity_tier, []).append(s)

    for tier in _LIQUIDITY_ORDER:
        items = grouped.get(tier)
        if not items:
            continue
        fig.add_trace(
            go.Scatter(
                x=[s.analysis.metrics.modified_duration for s in items],
                y=[s.analysis.metrics.ytm_annual_pct for s in items],
                mode="markers+text" if show_labels else "markers",
                text=[s.entry.short_label for s in items] if show_labels else None,
                textposition="top center",
                textfont=dict(size=10),
                name=f"Liquidez {tier}",
                marker=dict(
                    symbol="circle",
                    size=[_volume_marker_size(s.quote.primary_volume) for s in items],
                    color=LIQUIDITY_COLORS.get(tier, "#2563EB"),
                    opacity=0.88,
                    line=dict(color="#FFFFFF", width=1.6),
                ),
                hovertext=[_hover_text(s) for s in items],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis_title="Duración Modificada",
        yaxis_title="YTM (%)",
        hovermode="closest",
        dragmode=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=40, b=25),
        height=520,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.25)", zeroline=False)
    fig.update_yaxes(
        ticksuffix="%",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
    )
    return fig
