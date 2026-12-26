"""Pick a chart for a query result - rule-based, no LLM call.

Rules (first match wins):
  1 row, only numbers                 -> "metric"  (big number cards)
  time column + number                -> "line"    (month / year / date trends)
  text column + number, <= 30 rows    -> "bar"     (horizontal when labels are long or many)
  2+ number columns, > 2 rows         -> "scatter"
  anything else                       -> "table"   (no chart)

Rules are fast, free and predictable; an LLM choosing charts would add latency,
cost and randomness for little gain on typical analytics results.
"""
from dataclasses import dataclass
from decimal import Decimal

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure

TIME_WORDS = ("month", "year", "date", "day", "week", "quarter", "period", "time")
MAX_BAR_ROWS = 30

# Categorical slot 1 of the validated reference palette (dataviz skill): readable on
# both light and dark surfaces. Every chart here is single-series, so one hue is enough.
BRAND = "#257de0"


@dataclass
class ChartSpec:
    kind: str                          # metric | line | bar | scatter | table
    x: str | None = None
    y: str | None = None
    figure: Figure | None = None


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Database Decimals arrive as `object` columns: turn them into real numbers."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            sample = out[col].dropna()
            if len(sample) and all(isinstance(v, (Decimal, int, float)) for v in sample):
                out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _is_time(df: pd.DataFrame, col: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        return True
    return any(word in col.lower() for word in TIME_WORDS)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def _label(col: str) -> str:
    return col.replace("_", " ").capitalize()


def choose_chart(df: pd.DataFrame | None) -> ChartSpec:
    if df is None or df.empty:
        return ChartSpec("table")
    df = prepare(df)
    numeric = _numeric_columns(df)
    time_cols = [c for c in df.columns if _is_time(df, c)]
    measures = [c for c in numeric if c not in time_cols]
    # Text dimensions; hash ids make poor labels, so they are used only as a last resort
    texts = [c for c in df.columns if c not in numeric and c not in time_cols]
    labels = [c for c in texts if not c.endswith("_id")] or texts

    if len(df) == 1 and measures and not texts:
        return ChartSpec("metric")

    if time_cols and measures and len(df) > 1:
        x, y = time_cols[0], measures[0]
        data = df.sort_values(x)
        if not pd.api.types.is_datetime64_any_dtype(data[x]):
            data = data.assign(**{x: data[x].astype(str)})   # 2017 / "2017-03" as categories
        fig = px.line(data, x=x, y=y, markers=True, labels={x: _label(x), y: _label(y)},
                      color_discrete_sequence=[BRAND])
        return ChartSpec("line", x, y, style(fig))

    if labels and measures and 1 < len(df) <= MAX_BAR_ROWS:
        x, y = labels[0], measures[0]
        data = df.assign(**{x: df[x].astype(str)})
        horizontal = len(df) > 8 or data[x].str.len().max() > 12
        if horizontal:
            # biggest bar on top: plotly draws the first category at the bottom
            fig = px.bar(data.iloc[::-1], x=y, y=x, orientation="h",
                         labels={x: _label(x), y: _label(y)}, color_discrete_sequence=[BRAND])
            fig.update_layout(height=max(320, 28 * len(df) + 120))
        else:
            fig = px.bar(data, x=x, y=y, labels={x: _label(x), y: _label(y)},
                         color_discrete_sequence=[BRAND])
        return ChartSpec("bar", x, y, style(fig))

    if len(measures) >= 2 and len(df) > 2:
        x, y = measures[0], measures[1]
        fig = px.scatter(df, x=x, y=y, hover_data=labels[:1] or None,
                         labels={x: _label(x), y: _label(y)}, color_discrete_sequence=[BRAND])
        return ChartSpec("scatter", x, y, style(fig))

    return ChartSpec("table")


def style(fig: Figure) -> Figure:
    """Thin marks, recessive grid, one series -> no legend."""
    fig.update_traces(selector=dict(type="scatter", mode="lines+markers"),
                      line=dict(width=2), marker=dict(size=8))
    fig.update_traces(selector=dict(type="scatter", mode="markers"),
                      marker=dict(size=9, line=dict(width=1, color="white")))
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=4)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", hovermode="closest",
                      showlegend=False, bargap=0.25)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    return fig
