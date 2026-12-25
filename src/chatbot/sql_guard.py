"""Lexical/regex read-only SQL pre-validator paired with SQLite engine authorizer.

Security Architecture Note:
This module performs lexical/regex pre-validation (not full SQL AST parsing).
Primary enforcement against SQL injection, schema inspection, and mutations is
provided by (1) using predefined parameterized SQLAlchemy analytics queries for
all standard chatbot intents, and (2) enforcing SQLite `mode=ro` URI mode,
`PRAGMA query_only = ON`, and `sqlite3.Connection.set_authorizer` at the SQLite
compiler level inside `TrafficRepository.execute_readonly_sql`.
"""

from __future__ import annotations

import re
from typing import Set

ALLOWED_TABLES: Set[str] = {
    "video_sessions",
    "vehicles",
    "detections",
    "tracking_history",
    "counting_events",
    "parking_events",
    "entry_exit_events",
}

FORBIDDEN_SQL_KEYWORDS: Set[str] = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "TRIGGER",
    "REINDEX",
    "GRANT",
    "REVOKE",
    "EXEC",
    "EXECUTE",
    "LOAD_EXTENSION",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "INTO",
    "EXPLAIN",
    "ANALYZE",
    "SAVEPOINT",
    "RELEASE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "RANDOMBLOB",
    "ZEROBLOB",
    "SQLITE_MASTER",
    "SQLITE_SCHEMA",
    "SQLITE_TEMP_MASTER",
    "SQLITE_TEMP_SCHEMA",
}


class SQLValidationError(ValueError):
    """Raised when a generated SQL query fails read-only safety validation."""


def validate_readonly_sql(sql: str, max_rows: int = 100) -> str:
    """Validate that SQL is a single read-only SELECT over whitelisted tables."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL query")

    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    # Disallow SQL comments, stacked statements, and embedded NUL bytes
    if "\x00" in cleaned:
        raise SQLValidationError("Invalid control character in SQL")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise SQLValidationError("SQL comments are not allowed")
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are not allowed")

    upper = cleaned.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise SQLValidationError("Only read-only SELECT queries are permitted")

    # Token check for forbidden DDL/DML/set-op/schema-inspection keywords
    tokens = set(re.findall(r"\b[A-Z_][A-Z0-9_]*\b", upper))
    blocked = tokens.intersection(FORBIDDEN_SQL_KEYWORDS)
    if blocked:
        raise SQLValidationError(
            f"Forbidden SQL keyword(s) detected: {', '.join(sorted(blocked))}"
        )

    # Disallow schema-qualified names (e.g., main.vehicles, temp.sqlite_master)
    if re.search(r"\b(?:main|temp|sqlite_[a-z_]+)\s*\.", cleaned, flags=re.IGNORECASE):
        raise SQLValidationError("Schema-qualified or system-table references are not allowed")

    # Extract tables from FROM/JOIN clauses, including comma-separated joins
    from_clauses = re.findall(
        r"\bFROM\s+(.*?)(?=\bWHERE\b|\bGROUP\b|\bHAVING\b|\bORDER\b|\bLIMIT\b|$)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    join_tables = re.findall(
        r"\bJOIN\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        cleaned,
        flags=re.IGNORECASE,
    )

    referenced_tables = list(join_tables)
    for clause in from_clauses:
        # Remove subquery text from comma-split check; subqueries are checked by recursive FROM matches
        top_part = re.sub(r"\([^()]*\)", " ", clause)
        for segment in top_part.split(","):
            seg_clean = re.split(r"\b(?:LEFT|RIGHT|INNER|OUTER|CROSS|JOIN|ON)\b", segment, flags=re.IGNORECASE)[0].strip()
            if seg_clean:
                tbl_token = seg_clean.split()[0]
                if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tbl_token):
                    referenced_tables.append(tbl_token)

    if not referenced_tables:
        raise SQLValidationError("Query must reference at least one whitelisted table")

    for tbl in referenced_tables:
        if tbl.lower() not in ALLOWED_TABLES:
            raise SQLValidationError(f"Table '{tbl}' is not in the read-only whitelist")

    # Enforce row limit
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, flags=re.IGNORECASE)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > max_rows:
            cleaned = re.sub(
                r"\bLIMIT\s+\d+\b",
                f"LIMIT {max_rows}",
                cleaned,
                count=1,
                flags=re.IGNORECASE,
            )
    else:
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return cleaned
