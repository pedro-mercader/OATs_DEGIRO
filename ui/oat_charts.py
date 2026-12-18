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


def _build_label_annotations(
    valid: list[OatSnapshot],
    max_volume: float,
) -> list[dict]:
    """Place callout labels away from the curve, markers, and plot edges without overlaps."""
    if not valid:
        return []

    ordered = sorted(valid, key=lambda s: s.metrics.modified_duration)
    xs = [s.metrics.modified_duration for s in ordered]
    ys = [s.metrics.ytm_annual_pct for s in ordered]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1.0
    y_span = (y_max - y_min) or 1.0

    plot_w, plot_h = 920.0, 420.0
    box_h = 18.0
    markers: list[tuple[float, float, float]] = [
        (
            ((s.metrics.modified_duration - x_min) / x_span) * plot_w,
            ((y_max - s.metrics.ytm_annual_pct) / y_span) * plot_h,
            _volume_marker_size(s.quote.avg_volume_5d, max_volume=max_volume) / 2.0,
        )
        for s in ordered
    ]

    placed: list[tuple[float, float, float]] = []  # (cx, cy, half_w)
    annotations: list[dict] = []

    for idx, s in enumerate(ordered):
        x = s.metrics.modified_duration
        y = s.metrics.ytm_annual_pct
        px_x, px_y, radius = markers[idx]
        half_w = max(31.0, (len(s.entry.short_label) * 6.4 + 8.0) / 2.0)
        half_h = box_h / 2.0
        base_dist = int(round(radius + 20))
        direction = 1 if (s.curve_spread_bps is not None and s.curve_spread_bps < 0.0) else -1

        candidates: tuple[tuple[int, int], ...] = (
            (0, direction * base_dist),
            (0, -direction * base_dist),
            (0, direction * (base_dist + 22)),
            (-34, direction * (base_dist + 10)),
            (34, direction * (base_dist + 10)),
            (0, -direction * (base_dist + 22)),
            (-38, -direction * (base_dist + 10)),
            (38, -direction * (base_dist + 10)),
            (int(round(radius + half_w + 12)), 0),
            (-int(round(radius + half_w + 12)), 0),
        )

        chosen_ax, chosen_ay = candidates[0]
        best_score: tuple[float, int, float] | None = None

        for cand_ax, cand_ay in candidates:
            cx, cy = px_x + cand_ax, px_y + cand_ay
            overflow = (
                max(0.0, half_w - cx)
                + max(0.0, (cx + half_w) - plot_w)
                + max(0.0, half_h - cy)
                + max(0.0, (cy + half_h) - plot_h)
            )
            label_hits = sum(
                1
                for ox, oy, o_hw in placed
                if abs(cx - ox) < (half_w + o_hw) and abs(cy - oy) < box_h
            )
            marker_hits = sum(
                1
                for j, (mx, my, mr) in enumerate(markers)
                if j != idx
                and abs(cx - mx) < (half_w + mr + 2.0)
                and abs(cy - my) < (half_h + mr + 2.0)
            )
            hits = label_hits + marker_hits
            if overflow == 0.0 and hits == 0:
                chosen_ax, chosen_ay = cand_ax, cand_ay
                break

            min_dist = (
                min(math.hypot(cx - ox, cy - oy) for ox, oy, _ in placed)
                if placed
                else 1e6
            )
            score = (overflow, hits, -min_dist)
            if best_score is None or score < best_score:
                best_score = score
                chosen_ax, chosen_ay = cand_ax, cand_ay

        placed.append((px_x + chosen_ax, px_y + chosen_ay, half_w))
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
        annotations=_build_label_annotations(valid, max_volume=resolved_max_vol) if show_labels else [],
        showlegend=False,
        margin=dict(l=24, r=36, t=28, b=38),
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
