"""Plotly figures built from the backend's aggregated chart data."""

import pandas as pd
import plotly.graph_objects as go

from components.theme import BRAND, PALETTE


def style(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, **({"title": title} if title else {}))
    return fig


def chart_figure(chart: dict, stacked: bool = False, height: int = 420) -> go.Figure:
    kind, series = chart["type"], chart["series"]
    fig = go.Figure()
    if kind == "bar":
        for s in series:
            fig.add_bar(x=s["x"], y=s["y"], name=s["name"])
        fig.update_layout(barmode="stack" if stacked else "group")
    elif kind == "line":
        for s in series:
            fig.add_scatter(
                x=s["x"], y=s["y"], name=s["name"], mode="lines+markers", line={"width": 2.5}, marker={"size": 6}
            )
    elif kind == "scatter":
        for s in series:
            fig.add_scatter(x=s["x"], y=s["y"], name=s["name"], mode="markers", marker={"size": 7, "opacity": 0.7})
        trend = chart.get("extras", {}).get("trend")
        xs = [v for s in series for v in s["x"] if v is not None]
        if trend and xs:
            lo, hi = min(xs), max(xs)
            label = f"trend (r = {trend['r']:.2f})" if trend.get("r") is not None else "trend"
            fig.add_scatter(x=[lo, hi], y=[trend["intercept"] + trend["slope"] * lo, trend["intercept"] + trend["slope"] * hi], mode="lines", name=label,
                            line={"color": "#111827", "dash": "dash", "width": 1.5})  # fmt: skip
    elif kind == "pie" and series:
        s = series[0]
        fig.add_pie(labels=s["x"], values=s["y"], hole=0.5, textinfo="label+percent", marker={"colors": PALETTE})
    elif kind == "histogram" and series:
        edges = chart["extras"]["bin_edges"]
        widths = [b - a for a, b in zip(edges[:-1], edges[1:], strict=True)]
        for s in series:
            fig.add_bar(x=s["x"], y=s["y"], width=widths, name=s["name"], opacity=0.75 if len(series) > 1 else 1)
        fig.update_layout(barmode="overlay", bargap=0.02)
    fig.update_layout(
        title=chart.get("title") or "",
        xaxis_title=chart.get("x_label"),
        yaxis_title=chart.get("y_label"),
        showlegend=len(series) > 1 or kind == "scatter",
    )
    return style(fig, height)


def result_figure(columns: list[str], rows: list[list], reco: dict | None, height: int = 380) -> go.Figure | None:
    """A chart for an AI/SQL result, following the backend's chart recommendation."""
    if not reco or not rows:
        return None
    df = pd.DataFrame(rows, columns=columns)
    x, y, kind = reco.get("x"), reco.get("y"), reco["type"]
    if x not in df.columns or (y and y not in df.columns):
        return None
    fig = go.Figure()
    if kind == "bar":
        fig.add_bar(x=df[x].astype(str), y=df[y], marker_color=BRAND)
    elif kind == "line":
        d = df.sort_values(x)
        fig.add_scatter(x=d[x], y=d[y], mode="lines+markers", line={"color": BRAND, "width": 2.5})
    elif kind == "pie":
        fig.add_pie(labels=df[x].astype(str), values=df[y], hole=0.5, marker={"colors": PALETTE})
    elif kind == "scatter":
        fig.add_scatter(x=df[x], y=df[y], mode="markers", marker={"color": BRAND, "opacity": 0.7})
    elif kind == "histogram":
        fig.add_histogram(x=df[x], marker_color=BRAND)
    else:
        return None
    fig.update_layout(title=reco.get("title") or "", showlegend=False, xaxis_title=x, yaxis_title=y)
    return style(fig, height)


def heatmap(matrix: list[list], labels: list[str], title: str = "") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, zmin=-1, zmax=1, zmid=0, colorscale="RdBu_r", texttemplate="%{z:.2f}", textfont={"size": 11},
                               hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>"))  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title)
    return style(fig, max(320, 60 * len(labels) + 120))


def gauge(score: float, title: str = "Data quality score") -> go.Figure:
    color = "#10B981" if score >= 90 else "#84CC16" if score >= 75 else "#F59E0B" if score >= 55 else "#EF4444"
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, title={"text": title, "font": {"size": 14}}, number={"suffix": "/100"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}, "bgcolor": "#F1F5F9",
                                        "steps": [{"range": [0, 55], "color": "#FEE2E2"}, {"range": [55, 75], "color": "#FEF3C7"}, {"range": [75, 100], "color": "#ECFDF5"}]}))  # fmt: skip
    return style(fig, 260)


def horizontal_bars(labels: list[str], values: list[float], title: str, height: int | None = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=BRAND))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, showlegend=False)
    return style(fig, height or max(240, 36 * len(labels) + 90))
