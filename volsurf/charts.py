"""Plotly figures, shared by the dashboard and the clip renderer."""
import numpy as np
import plotly.graph_objects as go

from . import analytics

PAGE, INK, MUTED, GRID, AXIS = "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747"
QUOTE, FIT = "#338ced", "#e76624"
RICH, CHEAP = "#e76624", "#00a888"
# One-hue ramp that recedes into the dark page at the low end.
BLUES = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8"]
FONT = dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=MUTED, size=13)
VIEW = (0.6, 1.5)        # strikes shown in 3D, as a fraction of the forward
MAX_PINS = 6             # beyond this, labels on flagged quotes overlap, so only markers are drawn
DAY_TICKS = (1, 3, 7, 14, 30, 60, 90, 180, 365, 730, 1095)

VIEWS = {     # name -> (z-axis title, hover format, colour-bar title)
    "Implied vol": ("Implied vol, %", "IV %{z:.2f}%", "IV %"),
    "Local vol": ("Local vol, %", "Local vol %{z:.2f}%", "Local vol %"),
    "Gamma": ("Gamma per $1", "Gamma %{z:.4f}", "Gamma"),
    "Vega": ("Vega, $ per vol point", "Vega $%{z:.3f}", "Vega $"),
}


def surface_grid(chain, r, view, nk=90, nt=70):
    """(k, T, Z) for one 3D view."""
    Ts = r.surface.Ts
    kept = r.points.k[r.points.k.between(*np.log(VIEW))]
    k = np.linspace(kept.min(), kept.max(), nk)
    T = np.geomspace(Ts[0], Ts[-1], nt)
    if view == "Implied vol":
        T = np.unique(np.concatenate([Ts, T]))
        return k, T, np.array([r.surface.iv(k, t) for t in T]) * 100
    if view == "Local vol":
        return k, T, analytics.local_vol(r.surface, k, T) * 100
    gamma, vega = analytics.greeks(chain, r.surface, r.slices, k, T)
    return k, T, gamma if view == "Gamma" else vega


def surface_figure(chain, r, view="Implied vol", show_quotes=True, show_flags=True):
    k, T, Z = surface_grid(chain, r, view)
    title, hover, bar = VIEWS[view]
    X, days = np.exp(k) * 100, T * 365
    fig = go.Figure(go.Surface(
        x=X, y=days, z=Z, colorscale=[[i / 6, c] for i, c in enumerate(BLUES)],
        colorbar=dict(title=bar, thickness=12, len=0.6, outlinewidth=0),
        hovertemplate=f"Strike %{{x:.1f}}% of forward<br>%{{y:.0f}} days<br>{hover}<extra></extra>",
        lighting=dict(ambient=0.85, diffuse=0.35, specular=0.05, fresnel=0),
        contours=dict(x=dict(show=True, color="rgba(255,255,255,.25)", width=1)), name=view))
    if view == "Implied vol" and show_quotes:
        _add_quotes(fig, r.points[r.points.k.between(k[0], k[-1])], np.nanmax(Z) - np.nanmin(Z),
                    show_flags)

    ticks = [t for t in DAY_TICKS if days[0] * .9 <= t <= days[-1] * 1.1]
    axis = dict(gridcolor=GRID, backgroundcolor=PAGE, zerolinecolor=GRID)
    fig.update_layout(
        height=640, margin=dict(l=0, r=0, t=0, b=0), font=FONT, paper_bgcolor=PAGE, uirevision="keep",
        showlegend=len(fig.data) > 1, legend=dict(orientation="h", x=0, y=1),
        scene=dict(xaxis=dict(title="Strike, % of forward", **axis),
                   yaxis=dict(title="Days to expiry", type="log", tickvals=ticks,
                              ticktext=[str(t) for t in ticks], **axis),
                   zaxis=dict(title=title, **axis), aspectmode="manual",
                   aspectratio=dict(x=1.5, y=1.5, z=0.85),
                   camera=dict(eye=dict(x=1.5, y=-1.75, z=1.0), center=dict(x=0, y=0, z=-0.2))))
    return fig


def _add_quotes(fig, p, height, show_flags):
    def dots(d, name, color, symbol, size):
        fig.add_scatter3d(
            x=np.exp(d.k) * 100, y=d.dte, z=d.mid_iv * 100, mode="markers", name=name,
            marker=dict(size=size, color=color, symbol=symbol),
            customdata=np.stack([d.expiry, d.strike, d.side, d.bid, d.ask], -1),
            hovertemplate="%{customdata[0]} %{customdata[1]:g} %{customdata[2]}<br>Quote %{customdata[3]:.2f}"
                          " / %{customdata[4]:.2f}<br>IV %{z:.2f}%<extra>" + name + "</extra>")
    plain = p[p.flag == ""] if show_flags else p
    dots(plain, "Quotes", INK, "circle", 1.8 if len(p) < 1500 else 1.2)
    if not show_flags:
        return
    pins = (p.flag != "").sum() <= MAX_PINS
    for name, color, symbol in (("Rich", RICH, "diamond"), ("Cheap", CHEAP, "square")):
        d = p[p.flag == name]
        if d.empty:
            continue
        dots(d, name, color, symbol, 6 if pins else 4)
        if not pins:
            continue
        # A labelled pin, because cheap quotes sit underneath the surface.
        top = np.maximum(d.mid_iv, d.svi_iv) * 100 + 0.08 * height
        for x, y, lo, hi in zip(np.exp(d.k) * 100, d.dte, d.mid_iv * 100, top):
            fig.add_scatter3d(x=[x, x], y=[y, y], z=[lo, hi], mode="lines+text", text=["", name],
                              textposition="top center", textfont=dict(color=INK, size=13),
                              line=dict(color=INK, width=3), showlegend=False, hoverinfo="skip")


def _flat_layout(fig, F, ytitle):
    fig.add_vline(x=F, line=dict(color=MUTED, width=1.5, dash="dash"),
                  annotation_text=f"Forward {F:.2f}", annotation_font_color=MUTED)
    fig.update_layout(height=400, margin=dict(l=60, r=10, t=40, b=50), font=FONT, paper_bgcolor=PAGE,
                      plot_bgcolor=PAGE, legend=dict(orientation="h", x=0, y=1.15),
                      xaxis=dict(title="Strike", showgrid=False, linecolor=AXIS, zeroline=False),
                      yaxis=dict(title=ytitle, gridcolor=GRID, zeroline=False))
    return fig


def smile_figure(r, i):
    """Market vols and the fitted curve for the i-th expiry."""
    g = r.points[r.points.expiry == r.slices.expiry[i]].sort_values("strike")
    sl, F = r.surface.slices[i], r.slices.forward[i]
    k = np.linspace(sl.k_lo, sl.k_hi, 200)
    fig = go.Figure()
    fig.add_scatter(
        x=g.strike, y=g.mid_iv * 100, mode="markers", name="Market, with bid–ask range",
        marker=dict(size=8, color=QUOTE, line=dict(color=PAGE, width=1)),
        error_y=dict(type="data", symmetric=False, array=(g.ask_iv - g.mid_iv) * 100,
                     arrayminus=(g.mid_iv - g.bid_iv) * 100, color=QUOTE, thickness=1.2, width=0),
        customdata=np.stack([g.side, g.bid, g.ask, g.fair], -1),
        hovertemplate="%{x:g} %{customdata[0]}<br>Quote %{customdata[1]:.2f} / %{customdata[2]:.2f}"
                      "<br>Surface price %{customdata[3]:.2f}<br>IV %{y:.2f}%<extra></extra>")
    fig.add_scatter(x=F * np.exp(k), y=sl.iv(k) * 100, mode="lines", name=f"{r.model} fit",
                    line=dict(color=FIT, width=2),
                    hovertemplate="Strike %{x:.1f}<br>Fit %{y:.2f}%<extra></extra>")
    for flag, d in g[g.flag != ""].groupby("flag"):      # one label per kind, on the widest gap
        row = d.loc[d.edge_vol.idxmax()]
        text = flag if len(d) == 1 else f"{flag} ({len(d)} quotes)"
        fig.add_annotation(x=row.strike, y=row.mid_iv * 100, text=text, showarrow=True,
                           arrowcolor=MUTED, arrowwidth=1, ay=-28, ax=0, font=dict(color=INK))
    return _flat_layout(fig, F, "Implied vol, %")


def density_figure(r, i):
    """Implied density for the i-th expiry. Returns (figure, strikes, cumulative probability)."""
    sl, F = r.surface.slices[i], r.slices.forward[i]
    K = F * np.exp(np.linspace(sl.k_lo, sl.k_hi, 300))
    pdf, cdf = analytics.density(sl, F, K)
    fig = go.Figure(go.Scatter(
        x=K, y=pdf * 100, customdata=cdf * 100, mode="lines", line=dict(color=QUOTE, width=2),
        fill="tozeroy", fillcolor="rgba(51,140,237,.12)", showlegend=False,
        hovertemplate="Price %{x:.1f}<br>Chance of ending below %{customdata:.1f}%<extra></extra>"))
    _flat_layout(fig, F, "Probability per $1, %")
    fig.update_xaxes(title="Price at expiry")
    fig.update_yaxes(rangemode="tozero")
    return fig, K, cdf
