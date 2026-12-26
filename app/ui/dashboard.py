"""Fixed business dashboard: KPIs + standard charts from hand-written SQL.

Unlike the chat, nothing here goes through the LLM - these are known, trusted
queries, cached for an hour so the page loads instantly after the first visit.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from app.db.connection import run_query
from app.utils.charts import BRAND, prepare, style

KPI_SQL = """
SELECT
  (SELECT ROUND(SUM(price)::numeric, 2) FROM olist.order_items)                 AS revenue,
  (SELECT COUNT(*) FROM olist.orders)                                            AS orders,
  (SELECT COUNT(DISTINCT customer_unique_id) FROM olist.customers)               AS customers,
  (SELECT ROUND(AVG(review_score)::numeric, 2) FROM olist.order_reviews)         AS avg_review,
  (SELECT ROUND(100.0 * AVG(CASE WHEN order_delivered_customer_date
                                   > order_estimated_delivery_date THEN 1 ELSE 0 END)::numeric, 1)
     FROM olist.orders WHERE order_delivered_customer_date IS NOT NULL)          AS late_pct
"""

MONTHLY_SQL = """
SELECT TO_CHAR(DATE_TRUNC('month', o.order_purchase_timestamp), 'YYYY-MM') AS month,
       ROUND(SUM(oi.price)::numeric, 2) AS revenue
FROM olist.orders o JOIN olist.order_items oi ON oi.order_id = o.order_id
WHERE o.order_purchase_timestamp >= '2017-01-01' AND o.order_purchase_timestamp < '2018-09-01'
GROUP BY 1 ORDER BY 1
"""

CATEGORIES_SQL = """
SELECT t.product_category_name_english AS category, ROUND(SUM(oi.price)::numeric, 2) AS revenue
FROM olist.order_items oi
JOIN olist.products p ON p.product_id = oi.product_id
JOIN olist.product_category_translation t ON t.product_category_name = p.product_category_name
GROUP BY 1 ORDER BY revenue DESC LIMIT 10
"""

STATES_SQL = """
SELECT c.customer_state AS state, COUNT(*) AS orders
FROM olist.orders o JOIN olist.customers c ON c.customer_id = o.customer_id
GROUP BY 1 ORDER BY orders DESC LIMIT 10
"""

PAYMENTS_SQL = """
SELECT payment_type, COUNT(*) AS payments
FROM olist.order_payments WHERE payment_type <> 'not_defined'
GROUP BY 1 ORDER BY payments DESC
"""


@st.cache_data(ttl=3600, show_spinner=False)
def load(sql: str) -> pd.DataFrame:
    return prepare(run_query(sql))


def _bar(df, x, y, x_title, y_title, horizontal=False):
    if horizontal:
        fig = px.bar(df.iloc[::-1], x=y, y=x, orientation="h",
                     labels={x: x_title, y: y_title}, color_discrete_sequence=[BRAND])
    else:
        fig = px.bar(df, x=x, y=y, labels={x: x_title, y: y_title},
                     color_discrete_sequence=[BRAND])
    return style(fig)


def _chart(title: str, fig, df: pd.DataFrame, key: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.plotly_chart(fig, width="stretch", key=key)
        with st.expander("Table view"):
            st.dataframe(df, hide_index=True, width="stretch")


def render_dashboard() -> None:
    st.caption("Fixed queries on the full Olist dataset (2016-09 to 2018-10). "
               "Money in Brazilian reais (R$).")

    k = load(KPI_SQL).iloc[0]
    cols = st.columns(5)
    cols[0].metric("Revenue", f"R$ {k.revenue / 1e6:,.2f} M")
    cols[1].metric("Orders", f"{int(k.orders):,}")
    cols[2].metric("Customers", f"{int(k.customers):,}")
    cols[3].metric("Avg review", f"{k.avg_review:.2f} / 5")
    cols[4].metric("Late deliveries", f"{k.late_pct:.1f} %")

    monthly = load(MONTHLY_SQL)
    line = px.line(monthly, x="month", y="revenue", markers=True,
                   labels={"month": "Month", "revenue": "Revenue (R$)"},
                   color_discrete_sequence=[BRAND])
    _chart("Monthly revenue, Jan 2017 - Aug 2018", style(line), monthly, "dash_monthly")

    left, right = st.columns(2)
    with left:
        cats = load(CATEGORIES_SQL)
        _chart("Top 10 categories by revenue",
               _bar(cats, "category", "revenue", "Category", "Revenue (R$)", horizontal=True)
               .update_layout(height=420), cats, "dash_categories")
    with right:
        states = load(STATES_SQL)
        _chart("Top 10 customer states by orders",
               _bar(states, "state", "orders", "State", "Orders").update_layout(height=420),
               states, "dash_states")

    pays = load(PAYMENTS_SQL)
    _chart("Payments by method",
           _bar(pays, "payment_type", "payments", "Payment method", "Payments"),
           pays, "dash_payments")
