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

_LIQUIDITY_ORDER: tuple[str, ...] = ("Alta", "Media", "Baja", "Sin datos")


def _volume_marker_size(volume: float | int | None) -> float:
    """Scale Euronext Paris 5d average nominal volume smoothly into a readable marker diameter (px)."""
    if volume is None or volume <= 0:
        return 10.0
    return max(10.0, min(30.0, 4.5 + 4.7 * math.log10(max(float(volume), 10.0))))


def _hover_text(s: OatSnapshot) -> str:
    e = s.entry
    m = s.metrics
    q = s.quote
    lines = [
        f"<b>{e.name}</b> ({e.ticker})",
        f"YTM Anual: <b>{m.ytm_annual_pct:.3f}%</b>",
        f"Duración Modificada: <b>{m.modified_duration:.2f}</b> (Plazo: {m.years_to_maturity:.1f}a)",
        f"Precio Limpio: {m.clean_price_pct:.2f}% · Sucio: {m.dirty_price_pct:.2f}%",
        f"Convexidad: {m.convexity:.1f}",
    ]
    if s.curve_spread_bps is not None:
        lines.append(f"Spread vs. Curva: <b>{s.curve_spread_bps:+.1f} bps</b>")
    vol_str = f"€{q.avg_volume_5d:,.0f}/d" if q.avg_volume_5d is not None else "—"
    ses_str = (
        f" ({q.active_sessions_5d}/{q.sessions_5d_count} ses.)"
        if q.active_sessions_5d is not None and q.sessions_5d_count
        else ""
    )
    lines.append(f"Liquidez: <b>{q.liquidity_tier}</b> · Vol. 5d: {vol_str}{ses_str}")
    return "<br>".join(lines)


def _build_label_annotations(valid: list[OatSnapshot]) -> list[dict]:
    """Place callout labels away from the fitted curve and stagger nearby points to avoid overlaps."""
    if not valid:
        return []

    ordered = sorted(valid, key=lambda s: s.metrics.modified_duration)
    xs = [s.metrics.modified_duration for s in ordered]
    ys = [s.metrics.ytm_annual_pct for s in ordered]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1.0
    y_span = (y_max - y_min) or 1.0

    plot_w, plot_h = 820.0, 380.0
    box_w, box_h = 74.0, 18.0
    placed: list[tuple[float, float]] = []
    annotations: list[dict] = []

    for s in ordered:
        x = s.metrics.modified_duration
        y = s.metrics.ytm_annual_pct
        radius = _volume_marker_size(s.quote.avg_volume_5d) / 2.0
        base_dist = int(round(radius + 20))
        direction = 1 if (s.curve_spread_bps is not None and s.curve_spread_bps < 0.0) else -1

        px_x = ((x - x_min) / x_span) * plot_w
        px_y = ((y_max - y) / y_span) * plot_h

        candidates: tuple[tuple[int, int], ...] = (
            (0, direction * base_dist),
            (0, -direction * base_dist),
            (0, direction * (base_dist + 22)),
            (-30, direction * (base_dist + 10)),
            (30, direction * (base_dist + 10)),
            (0, -direction * (base_dist + 22)),
            (-34, -direction * (base_dist + 10)),
            (34, -direction * (base_dist + 10)),
        )

        chosen_ax, chosen_ay = candidates[0]
        best_min_dist = -1.0
        for cand_ax, cand_ay in candidates:
            cx, cy = px_x + cand_ax, px_y + cand_ay
            if not any(abs(cx - ox) < box_w and abs(cy - oy) < box_h for ox, oy in placed):
                chosen_ax, chosen_ay = cand_ax, cand_ay
                break
            min_dist = min(math.hypot(cx - ox, cy - oy) for ox, oy in placed)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                chosen_ax, chosen_ay = cand_ax, cand_ay

        placed.append((px_x + chosen_ax, px_y + chosen_ay))
        annotations.append(
            dict(
                x=x,
                y=y,
                text=s.entry.short_label,
                showarrow=True,
                arrowhead=0,
                arrowwidth=1,
                arrowcolor="rgba(148, 163, 184, 0.55)",
                ax=chosen_ax,
                ay=chosen_ay,
                standoff=int(round(radius + 2)),
                font=dict(size=10.5),
            )
        )

    return annotations


def build_ytm_vs_duration_chart(
    snapshots: Iterable[OatSnapshot],
    curve_fit: CurveFit,
    universe_size: int,
    show_labels: bool = True,
) -> go.Figure:
    """Plot YTM (%) vs. Modified Duration colored by liquidity with bubble size = 5d avg volume."""
    valid = [s for s in snapshots if s.metrics is not None]
    fig = go.Figure()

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

    for tier in _LIQUIDITY_ORDER:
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
                    size=[_volume_marker_size(s.quote.avg_volume_5d) for s in items],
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
        annotations=_build_label_annotations(valid) if show_labels else [],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=35),
        height=540,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.25)", zeroline=False)
    fig.update_yaxes(
        ticksuffix="%",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
    )
    return fig
