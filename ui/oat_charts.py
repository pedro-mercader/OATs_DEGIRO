"""Interactive Plotly chart for OAT YTM vs. Modified Duration colored by Euronext liquidity."""

from __future__ import annotations

import math
from typing import Iterable

import plotly.graph_objects as go

from core.oat_analyzer import CurveFit, OatSnapshot, evaluate_curve_from_coeffs

LIQUIDITY_COLORS: dict[str, str] = {
    "Alta": "#10B981",      # Emerald
    "Media": "#F59E0B",     # Amber
    "Baja": "#EF4444",      # Red
    "Sin datos": "#94A3B8", # Slate
}

LIQUIDITY_ORDER: tuple[str, ...] = ("Alta", "Media", "Baja", "Sin datos")


def _volume_marker_size(
    volume: float | int | None,
    max_volume: float = 100_000.0,
) -> float:
    """Map Euronext Paris 5d average nominal volume on a log scale into [10, 30] px."""
    if volume is None or volume <= 0:
        return 10.0
    lo_log = math.log10(1_000.0)
    hi_log = math.log10(max(float(max_volume), 10_000.0))
    if hi_log <= lo_log:
        return 18.0
    v_log = math.log10(max(float(volume), 1_000.0))
    t = max(0.0, min(1.0, (v_log - lo_log) / (hi_log - lo_log)))
    return 10.0 + 20.0 * t


def _hover_text(s: OatSnapshot) -> str:
    e = s.entry
    m = s.metrics
    return (
        f"<b>{e.name}</b> ({e.ticker})<br>"
        f"YTM Anual: <b>{m.ytm_annual_pct:.3f}%</b><br>"
        f"Duración Modificada: <b>{m.modified_duration:.2f}</b><br>"
        f"Convexidad: {m.convexity:.1f}"
    )


def build_ytm_vs_duration_chart(
    snapshots: Iterable[OatSnapshot],
    curve_fit: CurveFit,
    universe_size: int,
    max_volume: float | None = None,
) -> go.Figure:
    """Plot YTM (%) vs. Modified Duration colored by liquidity with bubble size = 5d avg volume."""
    valid = [s for s in snapshots if s.metrics is not None]
    fig = go.Figure()

    resolved_max_vol = (
        max_volume
        if max_volume is not None and max_volume > 0
        else max((s.quote.avg_volume_5d or 0.0) for s in valid) if valid else 100_000.0
    )

    if valid and curve_fit[0]:
        durs_visible = [s.metrics.modified_duration for s in valid]
        x_curve, y_curve = evaluate_curve_from_coeffs(
            curve_fit, x_min=min(durs_visible), x_max=max(durs_visible)
        )
        if len(x_curve) > 0:
            poly_deg = len(curve_fit[0]) - 1
            fig.add_trace(
                go.Scatter(
                    x=x_curve,
                    y=y_curve,
                    mode="lines",
                    name="Curva OAT",
                    line=dict(color="rgba(148, 163, 184, 0.7)", width=2, dash="dash"),
                    hovertemplate=(
                        f"<b>Curva OAT Nominal</b><br>"
                        f"Ajuste polinómico (grado {poly_deg}) sobre {universe_size} OATs<br>"
                        f"Duración Mod.: %{{x:.2f}}<br>"
                        f"YTM Curva: %{{y:.3f}}%<extra></extra>"
                    ),
                )
            )

    grouped: dict[str, list[OatSnapshot]] = {}
    for s in valid:
        grouped.setdefault(s.quote.liquidity_tier, []).append(s)

    for tier in LIQUIDITY_ORDER:
        items = grouped.get(tier)
        if not items:
            continue
        fig.add_trace(
            go.Scatter(
                x=[s.metrics.modified_duration for s in items],
                y=[s.metrics.ytm_annual_pct for s in items],
                mode="markers",
                name=f"Liquidez {tier}",
                marker=dict(
                    symbol="circle",
                    size=[
                        _volume_marker_size(s.quote.avg_volume_5d, max_volume=resolved_max_vol)
                        for s in items
                    ],
                    color=LIQUIDITY_COLORS.get(tier, "#2563EB"),
                    opacity=0.88,
                    line=dict(color="rgba(14, 17, 23, 0.85)", width=1.4),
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
        showlegend=False,
        margin=dict(l=20, r=20, t=18, b=35),
        height=520,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        ticksuffix="%",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
        automargin=True,
    )
    return fig
