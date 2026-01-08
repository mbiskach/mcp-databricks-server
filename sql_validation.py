"""
SQL validation utilities using sqlglot parser.

Provides validation for SQL queries to ensure only allowed operations are executed.
Properly handles CTEs (WITH clauses) by identifying the actual operation type.
"""
import os
import re
import sqlglot
from sqlglot import exp


# Default allowed SQL operations (read-only)
DEFAULT_ALLOWED_OPERATIONS = "SELECT,SHOW,DESCRIBE,EXPLAIN"

# Mapping from sqlglot expression types to operation names
SQLGLOT_TYPE_TO_OPERATION = {
    exp.Select: "SELECT",
    exp.Show: "SHOW",
    exp.Describe: "DESCRIBE",
    exp.Insert: "INSERT",
    exp.Update: "UPDATE",
    exp.Delete: "DELETE",
    exp.Merge: "MERGE",
    exp.Create: "CREATE",
    exp.Drop: "DROP",
    exp.Alter: "ALTER",
    exp.TruncateTable: "TRUNCATE",
    exp.Grant: "GRANT",
    exp.Revoke: "REVOKE",
}

# Commands that sqlglot parses as exp.Command (need first-word check)
COMMAND_OPERATIONS = {"SHOW", "EXPLAIN"}


def get_allowed_operations() -> set[str]:
    """Load allowed SQL operations from environment or use defaults."""
    ops = os.getenv("SQL_ALLOWED_OPERATIONS", DEFAULT_ALLOWED_OPERATIONS)
    return {op.strip().upper() for op in ops.split(",") if op.strip()}


def _get_operation_from_expression(expr: exp.Expression, sql: str) -> str | None:
    """Map sqlglot expression to operation name."""
    for exp_type, op_name in SQLGLOT_TYPE_TO_OPERATION.items():
        if isinstance(expr, exp_type):
            return op_name

    # Handle Command type (used for SHOW, EXPLAIN, etc.)
    if isinstance(expr, exp.Command):
        first_word = sql.strip().split()[0].upper() if sql.strip() else ""
        if first_word in COMMAND_OPERATIONS:
            return first_word

    return None


def _fallback_validation(sql: str, allowed: set[str], parse_info: str) -> tuple[bool, str | None]:
    """Fallback for unparseable SQL. Rejects WITH to prevent CTE bypass."""
    normalized = sql.strip()
    # Remove -- style comments at start
    while normalized.startswith("--"):
        normalized = normalized.split("\n", 1)[-1].strip()
    # Remove /* */ style comments at start
    normalized = re.sub(r"^/\*.*?\*/\s*", "", normalized, flags=re.DOTALL).strip()

    if not normalized:
        return False, "Empty SQL query"

    first_word = normalized.split()[0].upper() if normalized.split() else ""

    # Reject WITH in fallback mode - can't verify CTE contents
    if first_word == "WITH":
        return False, f"CTE queries could not be validated. Parse info: {parse_info}"

    if first_word not in allowed:
        return False, f"SQL operation '{first_word}' is not allowed. Allowed operations: {', '.join(sorted(allowed))}"

    return True, None


def validate_sql_query(sql: str) -> tuple[bool, str | None]:
    """
    Validate SQL query using sqlglot parser to identify the actual statement type.
    Properly handles CTEs by identifying the main operation.
    Returns (is_valid, error_message).
    """
    allowed = get_allowed_operations()

    normalized = sql.strip()
    if not normalized:
        return False, "Empty SQL query"

    try:
        parsed = sqlglot.parse_one(normalized, dialect="databricks")
    except sqlglot.errors.ParseError as e:
        return _fallback_validation(normalized, allowed, str(e))
    except Exception as e:
        return False, f"SQL parsing error: {str(e)}"

    if parsed is None:
        return False, "Failed to parse SQL query"

    operation = _get_operation_from_expression(parsed, normalized)

    if operation is None:
        return _fallback_validation(normalized, allowed, "Unknown statement type")

    if operation not in allowed:
        return False, f"SQL operation '{operation}' is not allowed. Allowed operations: {', '.join(sorted(allowed))}"

    return True, None


def validate_select_query(sql: str) -> tuple[bool, str | None]:
    """
    Validate that a SQL query is a single SELECT statement.
    Used for sql_query parameters in create_view and save_query_results.
    Returns (is_valid, error_message).
    """
    normalized = sql.strip()
    if not normalized:
        return False, "Empty SQL query"

    try:
        # Use parse() instead of parse_one() to detect statement chaining
        statements = sqlglot.parse(normalized, dialect="databricks")
    except sqlglot.errors.ParseError as e:
        return False, f"Failed to parse SQL query: {str(e)}"
    except Exception as e:
        return False, f"SQL parsing error: {str(e)}"

    if not statements:
        return False, "Failed to parse SQL query"

    # Reject multiple statements (e.g., "SELECT 1; DROP TABLE users")
    if len(statements) > 1:
        return False, "Multiple SQL statements not allowed"

    parsed = statements[0]

    if not isinstance(parsed, exp.Select):
        # Get the actual type for a helpful error message
        operation = _get_operation_from_expression(parsed, normalized)
        if operation:
            return False, f"Expected SELECT statement, got {operation}"
        return False, f"Expected SELECT statement, got {type(parsed).__name__}"

    return True, None
