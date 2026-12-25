"""Deterministic SQL security tests covering injection, mutations, and SQLite authorizer."""

import sqlite3

import pytest

from src.chatbot.sql_guard import SQLValidationError, validate_readonly_sql
from src.database.connection import DatabaseManager
from src.database.repository import TrafficRepository


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "INSERT INTO vehicles (session_id, track_id, primary_category, first_seen_frame, last_seen_frame, first_seen_sec, last_seen_sec, max_confidence) VALUES (1, 99, 'car', 1, 1, 0, 0, 1)",
        "UPDATE counting_events SET category = 'bus'",
        "DELETE FROM vehicles",
        "DROP TABLE counting_events",
        "ALTER TABLE vehicles ADD COLUMN hack TEXT",
        "CREATE TABLE evil (id INT)",
        "ATTACH DATABASE 'evil.db' AS evil",
        "DETACH DATABASE main",
        "PRAGMA table_info(vehicles)",
        "SELECT * FROM vehicles; DROP TABLE vehicles",
        "SELECT * FROM vehicles -- comment bypass",
        "SELECT * FROM vehicles /* block comment */",
        "SELECT track_id FROM vehicles UNION SELECT sql FROM sqlite_master",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM sqlite_schema",
        "SELECT * FROM vehicles, sqlite_master",
        "SELECT * FROM main.vehicles",
        "SELECT load_extension('/tmp/evil.so') FROM vehicles",
    ],
)
def test_sql_guard_blocks_all_forbidden_vectors(malicious_sql):
    with pytest.raises(SQLValidationError):
        validate_readonly_sql(malicious_sql)


def test_sql_guard_enforces_limit_and_valid_select():
    safe = validate_readonly_sql("SELECT track_id, category FROM vehicles", max_rows=50)
    assert safe.endswith("LIMIT 50")

    capped = validate_readonly_sql("SELECT track_id FROM vehicles LIMIT 9999", max_rows=50)
    assert capped.endswith("LIMIT 50")


def test_repository_readonly_sqlite_connection_blocks_writes_and_schema(tmp_path):
    db_file = tmp_path / "sec_test.db"
    db = DatabaseManager(f"sqlite:///{db_file}")
    repo = TrafficRepository(db)
    sess = repo.create_session("sec", "v.mp4", 640, 480, 25.0, 10, "yolo11n.pt")

    # Valid read query works through mode=ro + PRAGMA query_only + set_authorizer
    rows = repo.execute_readonly_sql("SELECT id, session_name FROM video_sessions")
    assert len(rows) == 1
    assert rows[0]["id"] == sess.id

    # Even if validate_readonly_sql were bypassed directly on a mode=ro connection, SQLite refuses writes
    ro_conn = sqlite3.connect(f"file:{db_file.resolve()}?mode=ro", uri=True)
    ro_conn.execute("PRAGMA query_only = ON;")
    with pytest.raises(sqlite3.OperationalError):
        ro_conn.execute("DELETE FROM video_sessions")
    ro_conn.close()

    # Whitelisted query works, unlisted/attack query fails
    with pytest.raises(SQLValidationError):
        repo.execute_readonly_sql("SELECT name FROM sqlite_master")
    db.dispose()
