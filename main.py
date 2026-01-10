from typing import Optional
import asyncio
from mcp.server.fastmcp import FastMCP
from databricks_formatter import format_query_results
from databricks_sdk_utils import (
    get_uc_table_details,
    get_uc_catalog_details,
    get_uc_schema_details,
    execute_databricks_sql,
    get_uc_all_catalogs_summary,
    validate_table_name,
    get_saved_queries_list
)
from sql_validation import validate_sql_query, validate_select_query


mcp = FastMCP("databricks")

@mcp.tool()
async def execute_sql_query(sql: str) -> str:
    """
    Executes a given SQL query against the Databricks SQL warehouse and returns the formatted results.

    Use this tool when you need to run specific SQL queries, such as SELECT, SHOW, or other DQL statements.
    This is ideal for targeted data retrieval or for queries that are too complex for the structured description tools.
    The results are returned in a human-readable, Markdown-like table format.

    By default, only read-only operations (SELECT, SHOW, DESCRIBE, WITH, EXPLAIN) are allowed.
    This can be configured via the SQL_ALLOWED_OPERATIONS environment variable.

    Args:
        sql: The complete SQL query string to execute.
    """
    # Validate query before execution
    is_valid, error_msg = validate_sql_query(sql)
    if not is_valid:
        return f"Query Rejected: {error_msg}"

    try:
        sdk_result = await asyncio.to_thread(execute_databricks_sql, sql_query=sql)
        
        status = sdk_result.get("status")
        if status == "failed":
            error_message = sdk_result.get("error", "Unknown query execution error.")
            details = sdk_result.get("details", "No additional details provided.")
            return f"SQL Query Failed: {error_message}\nDetails: {details}"
        elif status == "error":
            error_message = sdk_result.get("error", "Unknown error during SQL execution.")
            details = sdk_result.get("details", "No additional details provided.")
            return f"Error during SQL Execution: {error_message}\nDetails: {details}"
        elif status == "success":
            return format_query_results(sdk_result)
        else:
            # Should not happen if execute_databricks_sql always returns a known status
            return f"Received an unexpected status from query execution: {status}. Result: {sdk_result}"
            
    except Exception as e:
        return f"An unexpected error occurred while executing SQL query: {str(e)}"


@mcp.tool()
async def create_view(
    view_name: str,
    sql_query: str,
    replace_if_exists: Optional[bool] = False
) -> str:
    """
    Creates a view in Unity Catalog from a SQL query.

    Use this tool when you need to create a reusable view that encapsulates a SQL query.
    Views are virtual tables that execute the underlying query when accessed.

    Args:
        view_name: Fully qualified view name (catalog.schema.view_name).
        sql_query: The SELECT statement that defines the view.
        replace_if_exists: If True, uses CREATE OR REPLACE VIEW. Defaults to False.
    """
    # Validate view_name format to prevent SQL injection
    is_valid, error_msg = validate_table_name(view_name)
    if not is_valid:
        return f"Invalid view name: {error_msg}"

    # Validate sql_query is a SELECT statement
    is_valid, error_msg = validate_select_query(sql_query)
    if not is_valid:
        return f"Invalid sql_query: {error_msg}"

    # Construct CREATE VIEW statement
    create_stmt = "CREATE OR REPLACE VIEW" if replace_if_exists else "CREATE VIEW"
    full_sql = f"{create_stmt} {view_name} AS {sql_query}"

    try:
        sdk_result = await asyncio.to_thread(execute_databricks_sql, sql_query=full_sql)

        status = sdk_result.get("status")
        if status == "success":
            action = "replaced" if replace_if_exists else "created"
            return f"View '{view_name}' {action} successfully."
        elif status == "failed":
            error_message = sdk_result.get("error", "Unknown error.")
            details = sdk_result.get("details", "")
            return f"Failed to create view: {error_message}\nDetails: {details}"
        else:
            error_message = sdk_result.get("error", "Unknown error.")
            return f"Error creating view: {error_message}"

    except Exception as e:
        return f"An unexpected error occurred while creating view: {str(e)}"


@mcp.tool()
async def save_query_results(
    table_name: str,
    sql_query: str,
    comment: Optional[str] = None
) -> str:
    """
    Creates a table from a SQL query, saving both the results and the original query.

    Use this tool to snapshot query results for later analysis or reporting.
    The original SQL query is stored in a table property for reproducibility.

    Args:
        table_name: Fully qualified table name (catalog.schema.table_name).
        sql_query: The SELECT statement whose results will be saved.
        comment: Optional description of the query purpose or context.
    """
    # Validate table_name format to prevent SQL injection
    is_valid, error_msg = validate_table_name(table_name)
    if not is_valid:
        return f"Invalid table name: {error_msg}"

    # Validate sql_query is a SELECT statement
    is_valid, error_msg = validate_select_query(sql_query)
    if not is_valid:
        return f"Invalid sql_query: {error_msg}"

    # Escape single quotes in SQL for storage in TBLPROPERTIES (SQL standard: ' -> '')
    escaped_sql = sql_query.replace("'", "''")

    # Build TBLPROPERTIES
    properties = [f"'source_query' = '{escaped_sql}'"]
    if comment:
        escaped_comment = comment.replace("'", "''")
        properties.append(f"'comment' = '{escaped_comment}'")

    tblproperties = f"TBLPROPERTIES ({', '.join(properties)})"

    # Construct CTAS statement
    full_sql = f"CREATE TABLE {table_name} {tblproperties} AS {sql_query}"

    try:
        sdk_result = await asyncio.to_thread(execute_databricks_sql, sql_query=full_sql)

        status = sdk_result.get("status")
        if status == "success":
            # Get actual row count from the created table
            count_result = await asyncio.to_thread(
                execute_databricks_sql,
                sql_query=f"SELECT COUNT(*) as cnt FROM {table_name}"
            )
            row_count = "unknown"
            if count_result.get("status") == "success":
                data = count_result.get("data", [])
                if data:
                    row_count = data[0].get("cnt", "unknown")
            msg = f"Table '{table_name}' created successfully with {row_count} rows.\nOriginal query stored in table property 'source_query'."
            if comment:
                msg += f"\nTable comment: {comment}"
            return msg
        elif status == "failed":
            error_message = sdk_result.get("error", "Unknown error.")
            details = sdk_result.get("details", "")
            return f"Failed to create table: {error_message}\nDetails: {details}"
        else:
            error_message = sdk_result.get("error", "Unknown error.")
            return f"Error creating table: {error_message}"

    except Exception as e:
        return f"An unexpected error occurred while creating table: {str(e)}"


@mcp.tool()
async def rename_table(
    old_table_name: str,
    new_table_name: str
) -> str:
    """
    Renames a table in Unity Catalog.

    Use this tool to rename an existing table. Both the old and new names must be
    fully qualified (catalog.schema.table_name) and in the same schema.

    Args:
        old_table_name: Current fully qualified table name (catalog.schema.table_name).
        new_table_name: New fully qualified table name (catalog.schema.table_name).
    """
    # Validate old_table_name format to prevent SQL injection
    is_valid, error_msg = validate_table_name(old_table_name)
    if not is_valid:
        return f"Invalid old table name: {error_msg}"

    # Validate new_table_name format to prevent SQL injection
    is_valid, error_msg = validate_table_name(new_table_name)
    if not is_valid:
        return f"Invalid new table name: {error_msg}"

    # Verify both tables are in the same schema
    old_parts = old_table_name.split(".")
    new_parts = new_table_name.split(".")
    if old_parts[0] != new_parts[0] or old_parts[1] != new_parts[1]:
        return f"Cannot rename across schemas. Both tables must be in the same catalog.schema."

    # Construct ALTER TABLE RENAME statement
    full_sql = f"ALTER TABLE {old_table_name} RENAME TO {new_table_name}"

    try:
        sdk_result = await asyncio.to_thread(execute_databricks_sql, sql_query=full_sql)

        status = sdk_result.get("status")
        if status == "success":
            return f"Table renamed from '{old_table_name}' to '{new_table_name}' successfully."
        elif status == "failed":
            error_message = sdk_result.get("error", "Unknown error.")
            details = sdk_result.get("details", "")
            return f"Failed to rename table: {error_message}\nDetails: {details}"
        else:
            error_message = sdk_result.get("error", "Unknown error.")
            return f"Error renaming table: {error_message}"

    except Exception as e:
        return f"An unexpected error occurred while renaming table: {str(e)}"


@mcp.tool()
async def describe_uc_table(full_table_name: str, include_lineage: Optional[bool] = False) -> str:
    """
    Provides a detailed description of a specific Unity Catalog table.
    
    Use this tool to understand the structure (columns, data types, partitioning) of a single table.
    This is essential before constructing SQL queries against the table.
    
    Optionally, it can include comprehensive lineage information that goes beyond traditional 
    table-to-table dependencies:

    **Table Lineage:**
    - Upstream tables (tables this table reads from)
    - Downstream tables (tables that read from this table)
    
    **Notebook & Job Lineage:**
    - Notebooks that read from this table, including:
      * Notebook name and workspace path
      * Associated Databricks job information (job name, ID, task details)
    - Notebooks that write to this table with the same detailed context
    
    **Use Cases:**
    - Data impact analysis: understand what breaks if you modify this table
    - Code discovery: find notebooks that process this data for further analysis
    - Debugging: trace data flow issues by examining both table dependencies and processing code
    - Documentation: understand the complete data ecosystem around a table

    The lineage information allows LLMs and tools to subsequently fetch the actual notebook 
    code content for deeper analysis of data transformations and business logic.

    The output is formatted in Markdown.

    Args:
        full_table_name: The fully qualified three-part name of the table (e.g., `catalog.schema.table`).
        include_lineage: Set to True to fetch and include comprehensive lineage (tables, notebooks, jobs). 
                         Defaults to False. May take longer to retrieve but provides rich context for 
                         understanding data dependencies and enabling code exploration.
    """
    try:
        details_markdown = await asyncio.to_thread(
            get_uc_table_details,
            full_table_name=full_table_name,
            include_lineage=include_lineage
        )
        return details_markdown
    except ImportError as e:
        return f"Error initializing Databricks SDK utilities: {str(e)}. Please ensure DATABRICKS_HOST and DATABRICKS_TOKEN are set."
    except Exception as e:
        return f"Error getting detailed table description for '{full_table_name}': {str(e)}"

@mcp.tool()
async def describe_uc_catalog(catalog_name: str) -> str:
    """
    Provides a summary of a specific Unity Catalog, listing all its schemas with their names and descriptions.
    
    Use this tool when you know the catalog name and need to discover the schemas within it.
    This is often a precursor to describing a specific schema or table.
    The output is formatted in Markdown.

    Args:
        catalog_name: The name of the Unity Catalog to describe (e.g., `prod`, `dev`, `system`).
    """
    try:
        summary_markdown = await asyncio.to_thread(
            get_uc_catalog_details,
            catalog_name=catalog_name
        )
        return summary_markdown
    except ImportError as e:
        return f"Error initializing Databricks SDK utilities: {str(e)}. Please ensure DATABRICKS_HOST and DATABRICKS_TOKEN are set."
    except Exception as e:
        return f"Error getting catalog summary for '{catalog_name}': {str(e)}"

@mcp.tool()
async def describe_uc_schema(catalog_name: str, schema_name: str, include_columns: Optional[bool] = False) -> str:
    """
    Provides detailed information about a specific schema within a Unity Catalog.
    
    Use this tool to understand the contents of a schema, primarily its tables.
    Optionally, it can list all tables within the schema and their column details.
    Set `include_columns=True` to get column information, which is crucial for query construction but makes the output longer.
    If `include_columns=False`, only table names and descriptions are shown, useful for a quicker overview.
    The output is formatted in Markdown.

    Args:
        catalog_name: The name of the catalog containing the schema.
        schema_name: The name of the schema to describe.
        include_columns: If True, lists tables with their columns. Defaults to False for a briefer summary.
    """
    try:
        details_markdown = await asyncio.to_thread(
            get_uc_schema_details,
            catalog_name=catalog_name,
            schema_name=schema_name,
            include_columns=include_columns
        )
        return details_markdown
    except ImportError as e:
        return f"Error initializing Databricks SDK utilities: {str(e)}. Please ensure DATABRICKS_HOST and DATABRICKS_TOKEN are set."
    except Exception as e:
        return f"Error getting detailed schema description for '{catalog_name}.{schema_name}': {str(e)}"

@mcp.tool()
async def list_uc_catalogs() -> str:
    """
    Lists all available Unity Catalogs with their names, descriptions, and types.

    Use this tool as a starting point to discover available data sources when you don't know specific catalog names.
    It provides a high-level overview of all accessible catalogs in the workspace.
    The output is formatted in Markdown.
    """
    try:
        summary_markdown = await asyncio.to_thread(get_uc_all_catalogs_summary)
        return summary_markdown
    except ImportError as e:
        return f"Error initializing Databricks SDK utilities: {str(e)}. Please ensure DATABRICKS_HOST and DATABRICKS_TOKEN are set."
    except Exception as e:
        return f"Error listing catalogs: {str(e)}"


@mcp.tool()
async def list_saved_queries(limit: int = 100) -> str:
    """
    Lists all saved queries (tables created with save_query_results).

    Use this tool to discover previously saved query results along with the original SQL
    that generated them. This is useful for:
    - Finding saved analyses and reports
    - Understanding what queries generated specific result tables
    - Auditing data lineage from query snapshots

    Searches catalogs configured in SAVED_QUERIES_CATALOGS environment variable.

    Args:
        limit: Maximum number of results to return (default: 100).
    """
    try:
        result_markdown = await asyncio.to_thread(
            get_saved_queries_list,
            limit=limit
        )
        return result_markdown
    except ImportError as e:
        return f"Error initializing Databricks SDK utilities: {str(e)}. Please ensure DATABRICKS_HOST and DATABRICKS_TOKEN are set."
    except Exception as e:
        return f"Error listing saved queries: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport='stdio')