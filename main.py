"""
Expense Tracker MCP Server
==========================

An MCP (Model Context Protocol) server lets an AI assistant (Claude Desktop,
Claude Code, etc.) call your Python functions as "tools".

  - You write normal Python functions.
  - The @mcp.tool decorator turns each one into a tool the AI can call.
  - The function's type hints become the tool's input schema.
  - The docstring becomes the tool's description, which is how the AI decides
    WHEN to call it. Clear docstrings matter.

Data is stored in a local SQLite database (expenses.db), which ships with
Python, so there's nothing extra to install.
"""

import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

# ---------------------------------------------------------------------------
# 1. Setup
# ---------------------------------------------------------------------------

# The name shows up in the AI client's list of connected servers.
mcp = FastMCP("Expense Tracker")

def choose_db_path() -> Path:
    """Pick where expenses.db lives.

    1. EXPENSE_DB_PATH env var, if set (full path to the .db file).
    2. Next to this file, if that folder is writable (your laptop).
    3. Otherwise the system temp folder. On FastMCP Cloud the code folder is
       READ-ONLY, so writing there fails with "attempt to write a readonly
       database". The bundled expenses.db is copied over once as a starting point.

    Note: on the cloud, the temp folder is wiped on every redeploy/restart, so
    data there is NOT permanent. For permanent storage use an external database.
    """
    if os.environ.get("EXPENSE_DB_PATH"):
        return Path(os.environ["EXPENSE_DB_PATH"])

    bundled = Path(__file__).parent / "expenses.db"
    folder_writable = os.access(bundled.parent, os.W_OK)
    file_writable = not bundled.exists() or os.access(bundled, os.W_OK)
    if folder_writable and file_writable:
        return bundled

    writable = Path(tempfile.gettempdir()) / "expenses.db"
    if bundled.exists() and not writable.exists():
        # copyfile copies only the contents, not the read-only permission bits
        shutil.copyfile(bundled, writable)
    return writable


DB_PATH = choose_db_path()

# Categories and their subcategories live in categories.json, so you can
# add/rename them without touching code. The file is re-read on every call,
# so edits take effect immediately, no server restart needed.
# A fixed list keeps the data clean ("Food" vs "food" vs "foods" would
# otherwise be three separate categories in the summary).
CATEGORIES_PATH = Path(__file__).parent / "categories.json"


def load_categories() -> dict[str, list[str]]:
    """Read categories.json -> {"food": ["groceries", ...], ...}, all lowercase."""
    try:
        raw = json.loads(CATEGORIES_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        # e.g. a missing comma while you're editing the file
        raise ValueError(f"categories.json has invalid JSON: {e}") from e
    return {
        cat.strip().lower(): [sub.strip().lower() for sub in subs]
        for cat, subs in raw.items()
    }


# ---------------------------------------------------------------------------
# 2. Database helpers
# ---------------------------------------------------------------------------

@contextmanager
def get_db():
    """Open a DB connection, commit on success, and always close it.

    Usage:  with get_db() as conn: conn.execute(...)
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["amount"]
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create the tables the first time the server runs."""
    with get_db() as conn:
        # Money going OUT.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS expenses (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT    NOT NULL,      -- stored as 'YYYY-MM-DD'
                amount      REAL    NOT NULL CHECK (amount > 0),
                category    TEXT    NOT NULL,
                subcategory TEXT,
                note        TEXT    DEFAULT ''
            )
            """
        )
        # Migration: databases created before subcategories existed don't
        # have the column yet, so add it. CREATE TABLE IF NOT EXISTS above
        # won't change an existing table.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(expenses)")}
        if "subcategory" not in columns:
            conn.execute("ALTER TABLE expenses ADD COLUMN subcategory TEXT")
        # Money coming IN (salary, refunds, gifts...).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS credits (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT    NOT NULL,
                amount      REAL    NOT NULL CHECK (amount > 0),
                source      TEXT    NOT NULL,
                note        TEXT    DEFAULT ''
            )
            """
        )


def parse_date(value: str | None) -> str:
    """Return a valid 'YYYY-MM-DD' string. Defaults to today if empty.

    Storing dates as ISO strings means plain string comparison sorts them
    correctly ('2026-01-05' < '2026-11-28'), so date-range filters just work.
    """
    if not value:
        return date.today().isoformat()
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        # Raising inside a tool sends this message back to the AI, which can
        # then fix the input and try again.
        raise ValueError(f"Invalid date '{value}'. Use YYYY-MM-DD, e.g. 2026-11-28.")


def check_category(category: str) -> str:
    category = category.strip().lower()
    categories = load_categories()
    if category not in categories:
        raise ValueError(
            f"Unknown category '{category}'. Choose one of: {', '.join(categories)}"
        )
    return category


def check_subcategory(category: str, subcategory: str | None) -> str | None:
    """Validate that subcategory belongs to category. None/empty is allowed."""
    if not subcategory:
        return None
    subcategory = subcategory.strip().lower()
    allowed = load_categories().get(category, [])
    if subcategory not in allowed:
        raise ValueError(
            f"Unknown subcategory '{subcategory}' for '{category}'. "
            f"Choose one of: {', '.join(allowed)}"
        )
    return subcategory


# `Annotated[float, Field(gt=0)]` = "a float that must be greater than 0".
# FastMCP validates this BEFORE your function runs and also puts the rule
# (and description) into the schema the AI sees.
Amount = Annotated[float, Field(gt=0, description="Amount of money, must be positive")]
DateStr = Annotated[str | None, Field(description="Date as YYYY-MM-DD. Defaults to today.")]


# ---------------------------------------------------------------------------
# 3. Tools  (each @mcp.tool function becomes something the AI can call)
# ---------------------------------------------------------------------------

@mcp.tool
def add_expense(
    amount: Amount,
    # The tool schema is built once at startup, so we point to the resource
    # here instead of baking in a list that could go stale.
    category: Annotated[
        str,
        Field(description="Expense category. See the expense://categories "
                          "resource for valid values."),
    ],
    subcategory: Annotated[
        str | None,
        Field(description="Optional subcategory of the chosen category. "
                          "See the expense://categories resource for valid values."),
    ] = None,
    note: str = "",
    date: DateStr = None,
) -> dict:
    """Record a new expense (money spent)."""
    expense_date = parse_date(date)
    category = check_category(category)
    subcategory = check_subcategory(category, subcategory)

    with get_db() as conn:
        # Always use "?" placeholders, never f-strings, for values in SQL.
        # This prevents SQL injection and handles quoting for you.
        cur = conn.execute(
            "INSERT INTO expenses (date, amount, category, subcategory, note)"
            " VALUES (?, ?, ?, ?, ?)",
            (expense_date, amount, category, subcategory, note),
        )
    return {
        "status": "added",
        "id": cur.lastrowid,
        "date": expense_date,
        "amount": amount,
        "category": category,
        "subcategory": subcategory,
        "note": note,
    }


# readOnlyHint tells the client this tool doesn't change anything,
# so it's safe to call without asking the user for confirmation.
@mcp.tool(annotations={"readOnlyHint": True})
def list_expenses(
    start_date: DateStr = None,
    end_date: DateStr = None,
    category: str | None = None,
    subcategory: str | None = None,
    limit: Annotated[int, Field(ge=1, le=500)] = 50,
) -> list[dict]:
    """List expenses, newest first. Optionally filter by date range, category,
    and subcategory (subcategory requires category).

    If no dates are given, all expenses are included.
    """
    # Build the WHERE clause piece by piece, depending on which filters were given.
    conditions, params = [], []
    if start_date:
        conditions.append("date >= ?")
        params.append(parse_date(start_date))
    if end_date:
        conditions.append("date <= ?")
        params.append(parse_date(end_date))
    if category:
        category = check_category(category)
        conditions.append("category = ?")
        params.append(category)
    if subcategory:
        if not category:
            raise ValueError("Pass a category when filtering by subcategory.")
        conditions.append("subcategory = ?")
        params.append(check_subcategory(category, subcategory))

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    query = f"SELECT * FROM expenses {where} ORDER BY date DESC, id DESC LIMIT ?"
    params.append(limit)

    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


@mcp.tool(annotations={"readOnlyHint": True})
def summarize(
    start_date: DateStr = None,
    end_date: DateStr = None,
) -> dict:
    """Summarize finances for a period: total spent, spending per category
    (with a subcategory breakdown), total credits (income), and net balance (credits - expenses).

    Example: for November 2026 use start_date=2026-11-01, end_date=2026-11-30.
    If no dates are given, everything ever recorded is included.
    """
    conditions, params = [], []
    if start_date:
        conditions.append("date >= ?")
        params.append(parse_date(start_date))
    if end_date:
        conditions.append("date <= ?")
        params.append(parse_date(end_date))
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with get_db() as conn:
        # GROUP BY lets SQLite do the math for us: one row per category.
        by_category = conn.execute(
            f"""
            SELECT category, SUM(amount) AS total, COUNT(*) AS count
            FROM expenses {where}
            GROUP BY category
            ORDER BY total DESC
            """,
            params,
        ).fetchall()
        by_subcategory = conn.execute(
            f"""
            SELECT category, COALESCE(subcategory, 'uncategorized') AS subcategory,
                   SUM(amount) AS total, COUNT(*) AS count
            FROM expenses {where}
            GROUP BY category, subcategory
            ORDER BY total DESC
            """,
            params,
        ).fetchall()
        # COALESCE(x, 0) turns NULL (no rows) into 0.
        total_credits = conn.execute(
            f"SELECT COALESCE(SUM(amount), 0) FROM credits {where}", params
        ).fetchone()[0]

    total_expenses = sum(row["total"] for row in by_category)

    subs_per_category: dict[str, list[dict]] = {}
    for row in by_subcategory:
        subs_per_category.setdefault(row["category"], []).append(
            {"subcategory": row["subcategory"], "total": round(row["total"], 2), "count": row["count"]}
        )
    return {
        "period": {"from": start_date or "beginning", "to": end_date or "today"},
        "total_expenses": round(total_expenses, 2),
        "total_credits": round(total_credits, 2),
        "net_balance": round(total_credits - total_expenses, 2),
        "by_category": [
            {
                "category": row["category"],
                "total": round(row["total"], 2),
                "count": row["count"],
                "percent": round(row["total"] / total_expenses * 100, 1),
                "subcategories": subs_per_category.get(row["category"], []),
            }
            for row in by_category
        ],
    }


@mcp.tool
def edit_expense(
    expense_id: int,
    amount: Annotated[float | None, Field(gt=0)] = None,
    category: str | None = None,
    subcategory: str | None = None,
    note: str | None = None,
    date: str | None = None,
) -> dict:
    """Edit an existing expense. Only the fields you pass are changed.

    Pass subcategory="" to clear it. Changing the category without a new
    subcategory clears the old subcategory if it doesn't fit the new category.
    Use list_expenses first to find the expense id.
    """
    updates: dict[str, object] = {}
    if amount is not None:
        updates["amount"] = amount
    if category is not None or subcategory is not None:
        with get_db() as conn:
            current = conn.execute(
                "SELECT category, subcategory FROM expenses WHERE id = ?", (expense_id,)
            ).fetchone()
        if current is None:
            raise ValueError(f"No expense found with id {expense_id}.")
        new_category = check_category(category) if category is not None else current["category"]
        if subcategory is not None:
            updates["subcategory"] = check_subcategory(new_category, subcategory)
        elif current["subcategory"] not in load_categories().get(new_category, []):
            updates["subcategory"] = None  # old subcategory doesn't fit the new category
        if category is not None:
            updates["category"] = new_category
    if note is not None:
        updates["note"] = note
    if date is not None:
        updates["date"] = parse_date(date)

    if not updates:
        raise ValueError(
            "Nothing to update. Pass at least one of: amount, category, subcategory, note, date."
        )

    # The column names come from our own dict keys above (not from user input),
    # so putting them in the f-string is safe. Values still use "?".
    set_clause = ", ".join(f"{column} = ?" for column in updates)
    with get_db() as conn:
        cur = conn.execute(
            f"UPDATE expenses SET {set_clause} WHERE id = ?",
            [*updates.values(), expense_id],
        )
        if cur.rowcount == 0:
            raise ValueError(f"No expense found with id {expense_id}.")
        row = conn.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,)).fetchone()
    return {"status": "updated", "expense": dict(row)}


# destructiveHint warns the client that this deletes data, so it should
# ask the user before running it.
@mcp.tool(annotations={"destructiveHint": True})
def delete_expense(expense_id: int) -> dict:
    """Permanently delete an expense by its id.

    Use list_expenses first to find the id.
    """
    with get_db() as conn:
        row = conn.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,)).fetchone()
        if row is None:
            raise ValueError(f"No expense found with id {expense_id}.")
        conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
    # Return what was deleted so the user can see (and re-add if it was a mistake).
    return {"status": "deleted", "expense": dict(row)}


@mcp.tool
def add_credit(
    amount: Amount,
    source: Annotated[str, Field(description="Where the money came from, e.g. salary, refund, gift")],
    note: str = "",
    date: DateStr = None,
) -> dict:
    """Record money received (income, salary, refund, gift, cashback...)."""
    credit_date = parse_date(date)
    source = source.strip().lower()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO credits (date, amount, source, note) VALUES (?, ?, ?, ?)",
            (credit_date, amount, source, note),
        )
    return {
        "status": "added",
        "id": cur.lastrowid,
        "date": credit_date,
        "amount": amount,
        "source": source,
        "note": note,
    }


# ---------------------------------------------------------------------------
# 4. Resource  (read-only data the AI/client can load, like a file)
# ---------------------------------------------------------------------------
# Tools = actions the AI performs. Resources = information the AI can read.

@mcp.resource("expense://categories")
def get_categories() -> dict[str, list[str]]:
    """Valid expense categories, each mapped to its list of subcategories."""
    return load_categories()


# ---------------------------------------------------------------------------
# 5. Run
# ---------------------------------------------------------------------------

init_db()  # runs on import too, so `fastmcp dev` / `fastmcp run` also get tables

if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=8000)

