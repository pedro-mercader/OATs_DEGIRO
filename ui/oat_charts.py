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
    vol_str = f"€{q.primary_volume:,.0f}/d" if q.primary_volume is not None else "—"
    if q.active_sessions_5d is not None and q.sessions_5d_count:
        ses_str = f" ({q.active_sessions_5d}/{q.sessions_5d_count} ses.)"
    else:
        ses_str = ""
    lines.append(f"Liquidez: <b>{q.liquidity_tier}</b> · Vol. 5d: {vol_str}{ses_str}")
    return "<br>".join(lines)


def _build_label_annotations(valid: list[OatSnapshot]) -> list[dict]:
    """Place callout labels away from the fitted curve and stagger nearby points to avoid overlaps."""
    if not valid:
        return []

    ordered = sorted(valid, key=lambda s: s.analysis.metrics.modified_duration)
    xs = [s.analysis.metrics.modified_duration for s in ordered]
    ys = [s.analysis.metrics.ytm_annual_pct for s in ordered]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1.0
    y_span = (y_max - y_min) or 1.0

    # Approximate plot canvas in pixels for collision detection
    plot_w, plot_h = 820.0, 380.0
    box_w, box_h = 74.0, 18.0
    placed: list[tuple[float, float]] = []
    annotations: list[dict] = []

    for s in ordered:
        x = s.analysis.metrics.modified_duration
        y = s.analysis.metrics.ytm_annual_pct
        radius = _volume_marker_size(s.quote.primary_volume) / 2.0
        base_dist = int(round(radius + 20))

        # Place below the marker if the bond sits below the curve (away from the dashed line), else above
        direction = 1 if (s.curve_spread_bps is not None and s.curve_spread_bps < 0.0) else -1

        px_x = ((x - x_min) / x_span) * plot_w
        px_y = ((y_max - y) / y_span) * plot_h

        candidates: list[tuple[int, int]] = [
            (0, direction * base_dist),
            (0, -direction * base_dist),
            (0, direction * (base_dist + 22)),
            (-30, direction * (base_dist + 10)),
            (30, direction * (base_dist + 10)),
            (0, -direction * (base_dist + 22)),
            (-34, -direction * (base_dist + 10)),
            (34, -direction * (base_dist + 10)),
        ]

        chosen_ax, chosen_ay = candidates[0]
        best_min_dist = -1.0
        for cand_ax, cand_ay in candidates:
            cx = px_x + cand_ax
            cy = px_y + cand_ay
            collides = any(abs(cx - ox) < box_w and abs(cy - oy) < box_h for ox, oy in placed)
            if not collides:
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
    show_curve: bool = True,
    show_labels: bool = True,
    curve_reference: Iterable[OatSnapshot] | None = None,
    curve_fit: tuple[tuple[float, ...] | None, float | None, float | None] | None = None,
) -> go.Figure:
    """Plot YTM (%) vs. Modified Duration colored by liquidity with bubble size = 5d avg volume."""
    valid = [s for s in snapshots if s.analysis is not None]
    ref_list = [s for s in curve_reference if s.analysis is not None] if curve_reference is not None else valid
    fig = go.Figure()

    if show_curve and valid:
        durs_visible = [s.analysis.metrics.modified_duration for s in valid]
        if curve_fit is not None:
            coeffs, d_min, d_max = curve_fit
            x_curve, y_curve = evaluate_curve_from_coeffs(
                coeffs, d_min, d_max, x_min=min(durs_visible), x_max=max(durs_visible)
            )
            poly_deg = (len(coeffs) - 1) if coeffs else (3 if len(ref_list) >= 7 else 2)
        else:
            x_curve, y_curve = fit_ytm_vs_duration_curve(
                ref_list,
                x_min=min(durs_visible),
                x_max=max(durs_visible),
            )
            poly_deg = 3 if len(ref_list) >= 7 else 2

        if len(x_curve) > 0:
            n_ref = len(ref_list)
            fig.add_trace(
                go.Scatter(
                    x=x_curve,
                    y=y_curve,
                    mode="lines",
                    name="Curva OAT",
                    line=dict(color="rgba(148, 163, 184, 0.7)", width=2, dash="dash"),
                    hovertemplate=(
                        f"<b>Curva OAT Nominal</b><br>"
                        f"Ajuste polinómico (grado {poly_deg}) sobre {n_ref} OATs<br>"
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
                x=[s.analysis.metrics.modified_duration for s in items],
                y=[s.analysis.metrics.ytm_annual_pct for s in items],
                mode="markers",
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

    annotations = _build_label_annotations(valid) if show_labels else []

    fig.update_layout(
        xaxis_title="Duración Modificada",
        yaxis_title="YTM (%)",
        hovermode="closest",
        dragmode=False,
        annotations=annotations,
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
