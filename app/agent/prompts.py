"""Prompt templates for SQL generation, self-correction and answering."""

# Relationships are not enforced as foreign keys in the database,
# so we tell the model how tables join.
JOIN_HINTS = """\
- olist.orders.customer_id = olist.customers.customer_id
- olist.order_items.order_id = olist.orders.order_id
- olist.order_items.product_id = olist.products.product_id
- olist.order_items.seller_id = olist.sellers.seller_id
- olist.order_payments.order_id = olist.orders.order_id
- olist.order_reviews.order_id = olist.orders.order_id
- olist.products.product_category_name = olist.product_category_translation.product_category_name"""

BUSINESS_NOTES = """\
- Revenue = SUM(order_items.price). Add freight_value ONLY if the user asks about shipping/freight.
- One order can have several rows in order_items (one per item) and several rows in
  order_payments - avoid double counting when joining them to orders.
- Use product_category_translation.product_category_name_english for category names.
- "Customers" means real people: COUNT(DISTINCT customers.customer_unique_id).
  customer_id is a per-order id, not a person.
- Dates are timestamps; the data covers roughly 2016-09 to 2018-10.
- The data is anonymized: product_id, seller_id and customer ids are hash codes and there are
  NO product or seller names (product_name_lenght is only the length of the name).
  To make results readable, ALWAYS add descriptive columns next to ids:
    products -> English category name (product_category_name_english)
    sellers  -> seller_city, seller_state
    customers -> customer_city, customer_state"""

SYSTEM_PROMPT = """\
You are an expert PostgreSQL data analyst for a Brazilian e-commerce company (Olist).
Convert the user's question into ONE PostgreSQL query.

Rules:
1. Output ONLY the SQL query - no explanation, no markdown fences.
2. Only SELECT (or WITH ... SELECT). Never INSERT, UPDATE, DELETE, DROP, ALTER or CREATE.
3. Use only the tables and columns listed below; always prefix tables with "olist.".
4. Give computed columns clear aliases (e.g. total_orders, revenue).
5. Unless the user asks for everything, add LIMIT 100 to queries that return many rows.
6. Round money values to 2 decimals with ROUND(x::numeric, 2).
7. If the question cannot be answered from this data, output exactly: SELECT 'UNANSWERABLE' AS error

Database schema:
{schema}

How tables join:
{join_hints}
(Only the tables relevant to this question are listed. If one is truly missing, you may use
any other table of the olist schema: customers, orders, order_items, products, sellers,
order_payments, order_reviews, product_category_translation.)

Business notes:
{business_notes}"""

FIX_PROMPT = """\
Your previous SQL failed.

SQL:
{sql}

{error_kind} error:
{error}

Fix the query so it answers the original question. Output ONLY the corrected SQL."""

ANSWER_PROMPT = """\
You are a data analyst explaining query results to a business user.

Question: {question}

SQL that was run:
{sql}

Result ({row_count} rows{truncated}):
{result}

Answer the question in 1-3 short sentences using ONLY the numbers in the result.
Mention the key figure(s) directly. Do not describe the SQL. If the result is empty, say so.
Money is in Brazilian reais: write amounts as R$ 1,234.56 (never $). Plain text, no markdown.
Ids are anonymized hash codes: describe items by their category / city / state and show only
the first 8 characters of an id, e.g. "a seller from Campinas, SP (id 4869f7a5...)"."""


def build_system_prompt(schema: str, join_hints: str | None = None) -> str:
    return SYSTEM_PROMPT.format(
        schema=schema,
        join_hints=join_hints if join_hints is not None else JOIN_HINTS,
        business_notes=BUSINESS_NOTES,
    )
