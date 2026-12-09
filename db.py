import os
import psycopg2
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def get_conn():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def init_db():
    """Creates/updates the civic_issues table and enables pgvector."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS civic_issues (
                    id SERIAL PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    locality TEXT NOT NULL,
                    department TEXT NOT NULL,
                    severity_score INTEGER NOT NULL,
                    report_count INTEGER DEFAULT 1,
                    image_url TEXT,
                    status TEXT DEFAULT 'OPEN',
                    embedding vector(384),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("ALTER TABLE civic_issues ADD COLUMN IF NOT EXISTS sla_hours INTEGER DEFAULT 48;")
            cur.execute("ALTER TABLE civic_issues ADD COLUMN IF NOT EXISTS verification_note TEXT DEFAULT 'Text-only report';")
            cur.execute("ALTER TABLE civic_issues ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMP;")
        conn.commit()
        print("Database initialized successfully!")
    finally:
        conn.close()


def find_duplicate_issue(embedding, locality, threshold=0.65):
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, title, department, severity_score, report_count, image_url,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM civic_issues
                WHERE status = 'OPEN' AND LOWER(locality) = LOWER(%s)
                ORDER BY embedding <=> %s::vector
                LIMIT 1;
            """, (embedding, locality, embedding))
            match = cur.fetchone()
            if match and match["similarity"] >= threshold:
                return dict(match)
            return None
    finally:
        conn.close()


def increment_issue_count(issue_id, new_severity):
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                UPDATE civic_issues
                SET report_count = report_count + 1,
                    severity_score = LEAST(100, GREATEST(severity_score, %s) + 5)
                WHERE id = %s
                RETURNING id, title, locality, department, severity_score, report_count, sla_hours, verification_note, image_url, status;
            """, (new_severity, issue_id))
            updated = dict(cur.fetchone())
        conn.commit()
        return updated
    finally:
        conn.close()


def create_new_issue(title, description, locality, department, severity, sla_hours, verification_note, image_url, embedding):
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                INSERT INTO civic_issues (title, description, locality, department, severity_score, sla_hours, verification_note, image_url, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                RETURNING id, title, locality, department, severity_score, report_count, sla_hours, verification_note, image_url, status;
            """, (title, description, locality, department, severity, sla_hours, verification_note, image_url, embedding))
            created = dict(cur.fetchone())
        conn.commit()
        return created
    finally:
        conn.close()


def get_issues_by_status(status="OPEN"):
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, title, description, locality, department, severity_score, report_count,
                       sla_hours, verification_note, image_url, status, created_at, resolved_at
                FROM civic_issues
                WHERE status = %s
                ORDER BY severity_score DESC, report_count DESC, created_at DESC;
            """, (status.upper(),))
            return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


def semantic_search_issues(query_embedding, status="OPEN", limit=12):
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, title, description, locality, department, severity_score, report_count,
                       sla_hours, verification_note, image_url, status,
                       1 - (embedding <=> %s::vector) AS match_score
                FROM civic_issues
                WHERE status = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """, (query_embedding, status.upper(), query_embedding, limit))
            return [dict(row) for row in cur.fetchall() if row["match_score"] >= 0.25]
    finally:
        conn.close()


def resolve_issue(issue_id):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE civic_issues SET status = 'RESOLVED', resolved_at = CURRENT_TIMESTAMP WHERE id = %s;", (issue_id,))
        conn.commit()
    finally:
        conn.close()


def reopen_issue(issue_id):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE civic_issues SET status = 'OPEN', resolved_at = NULL WHERE id = %s;", (issue_id,))
        conn.commit()
    finally:
        conn.close()


def get_stats():
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    COUNT(*) FILTER (WHERE status = 'OPEN') AS active_tickets,
                    COUNT(*) FILTER (WHERE status = 'RESOLVED') AS resolved_tickets,
                    COUNT(*) FILTER (WHERE status = 'OPEN' AND severity_score >= 75) AS critical_alerts,
                    COALESCE(SUM(report_count - 1), 0) AS duplicates_prevented
                FROM civic_issues;
            """)
            return dict(cur.fetchone())
    finally:
        conn.close()


def get_analytics_data():
    """Aggregates open & total incidents by department and locality for dashboard charts."""
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT department, COUNT(*)::int AS count, COALESCE(SUM(report_count), 0)::int AS total_reports
                FROM civic_issues
                WHERE status = 'OPEN'
                GROUP BY department
                ORDER BY total_reports DESC;
            """)
            by_dept = [dict(r) for r in cur.fetchall()]

            cur.execute("""
                SELECT locality, COUNT(*)::int AS count, COALESCE(SUM(report_count), 0)::int AS total_reports
                FROM civic_issues
                WHERE status = 'OPEN'
                GROUP BY locality
                ORDER BY total_reports DESC
                LIMIT 6;
            """)
            by_locality = [dict(r) for r in cur.fetchall()]

            return {"by_department": by_dept, "by_locality": by_locality}
    finally:
        conn.close()
