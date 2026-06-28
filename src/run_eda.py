import re
from pathlib import Path

from src.config import SQL_SCRIPTS_DIR, REPORT_DIR
from notebooks.eda_plots import run_all as generate_plots
from src.setup_db import run_sql_query


def split_sql_statements(sql_text):
    statements = []
    current = []
    for line in sql_text.split("\n"):
        stripped = line.strip()
        current.append(line)
        if stripped.endswith(";") and not stripped.startswith("--"):
            statements.append("\n".join(current))
            current = []
    if current:
        statements.append("\n".join(current))
    return statements


def run_sql_queries():
    sql_file = SQL_SCRIPTS_DIR / "sql_queries.sql"
    if not sql_file.exists():
        print(f"SQL file not found: {sql_file}")
        return

    print("\n=== Running SQL Queries ===\n")
    raw_sql = sql_file.read_text(encoding="utf-8")
    statements = split_sql_statements(raw_sql)

    output_lines = []
    query_num = 0

    for stmt in statements:
        cleaned = stmt.strip()
        if not cleaned or cleaned == ";":
            continue
        has_sql = any(
            l.strip() and not l.strip().startswith("--")
            for l in cleaned.split("\n")
        )
        if not has_sql:
            continue

        comment = []
        for l in cleaned.split("\n"):
            s = l.strip()
            if s.startswith("--"):
                comment.append(s.lstrip("- "))

        query_num += 1
        try:
            df = run_sql_query(cleaned)
            output_lines.append(f"\n{'='*60}")
            output_lines.append(f"Query {query_num}")
            for c in comment[:3]:
                output_lines.append(f"  {c}")
            output_lines.append(f"{'='*60}")
            output_lines.append(df.to_string(index=False))
            output_lines.append(f"  ({len(df)} rows)")
        except Exception as e:
            output_lines.append(f"\n  Query {query_num} Error: {e}")
            for c in comment[:2]:
                output_lines.append(f"  {c}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "sql_query_results.txt"
    report_path.write_text("\n".join(output_lines), encoding="utf-8")
    print(f"SQL results saved to: {report_path}")
    print(f"  ({query_num} queries executed)")


if __name__ == "__main__":
    generate_plots()
    run_sql_queries()
    print("\n=== Phase 2 Complete ===")
    print(f"Plots: {REPORT_DIR}")
    print(f"SQL results: {REPORT_DIR / 'sql_query_results.txt'}")
