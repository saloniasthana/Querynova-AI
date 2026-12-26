"""Tests for rule-based chart selection (no database or LLM)."""
from decimal import Decimal

import pandas as pd

from app.utils.charts import choose_chart, prepare


def test_single_number_is_metric():
    assert choose_chart(pd.DataFrame({"total_orders": [99441]})).kind == "metric"


def test_decimal_values_become_numbers():
    df = prepare(pd.DataFrame({"revenue": [Decimal("10.50"), Decimal("3.25")]}))
    assert pd.api.types.is_numeric_dtype(df["revenue"])


def test_month_trend_is_line():
    df = pd.DataFrame({"month": ["2017-02", "2017-01", "2017-03"], "orders": [5, 3, 8]})
    spec = choose_chart(df)
    assert spec.kind == "line" and spec.x == "month" and spec.y == "orders"


def test_year_number_is_time_axis_not_measure():
    df = pd.DataFrame({"year": [2016, 2017, 2018], "orders": [329, 45101, 54011]})
    spec = choose_chart(df)
    assert spec.kind == "line" and spec.y == "orders"


def test_category_ranking_is_bar():
    df = pd.DataFrame({"category": ["a", "b", "c"], "revenue": [Decimal("3"), Decimal("2"), Decimal("1")]})
    assert choose_chart(df).kind == "bar"


def test_bar_prefers_readable_label_over_hash_id():
    df = pd.DataFrame({"seller_id": ["4869f7a5dfa2", "53243585a1d6"],
                       "seller_city": ["guariba", "lauro de freitas"], "revenue": [10.0, 8.0]})
    assert choose_chart(df).x == "seller_city"


def test_two_measures_is_scatter():
    df = pd.DataFrame({"weight_g": [100, 200, 300, 400], "freight": [10.0, 15.0, 22.0, 30.0]})
    assert choose_chart(df).kind == "scatter"


def test_empty_or_too_many_rows_is_table():
    assert choose_chart(pd.DataFrame()).kind == "table"
    big = pd.DataFrame({"city": [f"c{i}" for i in range(100)], "n": range(100)})
    assert choose_chart(big).kind == "table"
