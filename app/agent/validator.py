"""Static SQL validation with sqlglot (a real SQL parser, not regex).

Checks, in order:
1. The SQL parses as PostgreSQL.
2. Exactly one statement.
3. The statement is a read-only query (SELECT / WITH / UNION).
4. No write/DDL operation hidden anywhere inside it (e.g. in a CTE).
5. Every table referenced exists in the `olist` schema.

Column-level mistakes are left to the database: its error message is
precise and is fed back to the LLM by the self-correction loop.
"""
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Drop, exp.Create,
    exp.Alter, exp.TruncateTable, exp.Copy, exp.Grant, exp.Command,
)


def validate_sql(sql: str, allowed_tables: set[str], schema: str = "olist") -> str | None:
    """Return an error message if the SQL is invalid/unsafe, otherwise None."""
    if not sql or not sql.strip():
        return "Empty SQL."

    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except ParseError as exc:
        return f"SQL syntax error: {str(exc).splitlines()[0]}"

    if len(statements) != 1:
        return "Exactly one SQL statement is allowed."
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        return f"Only SELECT queries are allowed (got {tree.key.upper()})."

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return f"Forbidden operation inside query: {node.key.upper()}."

    cte_names = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name, db = table.name, table.db
        if not name:                      # table functions, e.g. generate_series()
            continue
        if not db and name in cte_names:  # reference to a WITH ... AS (...) block
            continue
        if db and db != schema:
            return f"Only the '{schema}' schema may be queried (found '{db}.{name}')."
        if name not in allowed_tables:
            return (f"Unknown table '{name}'. Available tables: "
                    + ", ".join(sorted(allowed_tables)))
    return None
