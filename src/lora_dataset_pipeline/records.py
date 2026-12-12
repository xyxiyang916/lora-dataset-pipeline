"""SQLite journal. A move intent is committed before its filesystem operation."""
from contextlib import closing, contextmanager
import hashlib
import json
import sqlite3


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


QUALITY_SCHEMA = """CREATE TABLE IF NOT EXISTS processing_records (
                id INTEGER PRIMARY KEY, relative_path TEXT NOT NULL, sha256 TEXT,
                signature TEXT, policy_id TEXT NOT NULL REFERENCES policies(id),
                destination TEXT CHECK(destination IN ('output','quality','input')),
                metrics TEXT, reasons TEXT, state TEXT NOT NULL CHECK(state IN ('pending','moved','kept','error')),
                error TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                finished_at TEXT
            );"""


def ensure_quality_schema(db):
    table = db.execute("SELECT sql FROM sqlite_schema WHERE name='processing_records'").fetchone()
    if table is None:
        db.execute(QUALITY_SCHEMA)
    elif "'kept'" not in table[0]:
        # Rebuild to extend SQLite CHECK constraints, preserving record IDs referenced by detections.
        db.execute("PRAGMA foreign_keys=OFF")
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(QUALITY_SCHEMA.replace("processing_records", "quality_migration", 1))
                db.execute("INSERT INTO quality_migration SELECT * FROM processing_records")
                db.execute("DROP TABLE processing_records")
                db.execute("ALTER TABLE quality_migration RENAME TO processing_records")
        finally:
            db.execute("PRAGMA foreign_keys=ON")


@contextmanager
def database(path):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        ensure_quality_schema(db)
        if "source_paths" not in {r["name"] for r in db.execute("PRAGMA table_info(processing_records)")}:
            db.execute("ALTER TABLE processing_records ADD COLUMN source_paths TEXT")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS detection_tools (name TEXT PRIMARY KEY, script TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS detections (
                record_id INTEGER NOT NULL REFERENCES processing_records(id), task TEXT NOT NULL, target TEXT NOT NULL,
                status TEXT NOT NULL, result TEXT, error TEXT, PRIMARY KEY(record_id,task)
            );
            CREATE TABLE IF NOT EXISTS policies (
                id TEXT PRIMARY KEY, settings TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quality_scan (
                id INTEGER PRIMARY KEY CHECK(id=1), policy_id TEXT REFERENCES policies(id));
            CREATE TABLE IF NOT EXISTS focus_results (
                source TEXT NOT NULL, target TEXT NOT NULL, fingerprint TEXT NOT NULL,
                metrics TEXT NOT NULL, policy TEXT, decisions TEXT,
                PRIMARY KEY(source,target));
            CREATE TABLE IF NOT EXISTS crop_files (
                path TEXT PRIMARY KEY, source TEXT NOT NULL, target TEXT NOT NULL,
                fingerprint TEXT NOT NULL, signature TEXT, target_description TEXT);
            CREATE TABLE IF NOT EXISTS crop_captions (
                path TEXT PRIMARY KEY REFERENCES crop_files(path) ON DELETE CASCADE,
                revision TEXT, fingerprint TEXT, caption TEXT, trace TEXT, error TEXT);
            CREATE INDEX IF NOT EXISTS crop_source ON crop_files(source,target);
            CREATE UNIQUE INDEX IF NOT EXISTS pending_path ON processing_records(relative_path) WHERE state='pending';
            CREATE INDEX IF NOT EXISTS path_history ON processing_records(relative_path,id);
            CREATE INDEX IF NOT EXISTS content_history ON processing_records(sha256);
        """)
        if "target_description" not in {r["name"] for r in db.execute("PRAGMA table_info(crop_files)")}:
            db.execute("ALTER TABLE crop_files ADD COLUMN target_description TEXT")
        if "bucket" not in {r["name"] for r in db.execute("PRAGMA table_info(crop_files)")}:
            db.execute("ALTER TABLE crop_files ADD COLUMN bucket TEXT NOT NULL DEFAULT 'output' CHECK(bucket IN ('output','clear'))")
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='grounding_results'").fetchone():
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS grounding_results (
                    relative_path TEXT NOT NULL, sha256 TEXT NOT NULL, task TEXT NOT NULL,
                    target TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
                    PRIMARY KEY(relative_path,sha256,task))""")
                db.execute("""INSERT OR IGNORE INTO grounding_results
                    SELECT r.relative_path,r.sha256,d.task,d.target,d.status,d.result,d.error
                    FROM detections d JOIN processing_records r ON d.record_id=r.id
                    WHERE r.sha256 IS NOT NULL ORDER BY r.id DESC""")
        yield db


def register_policy(db, rules):
    value = encode(rules.policy())
    key = hashlib.sha256(value.encode()).hexdigest()
    with db:
        db.execute("INSERT OR IGNORE INTO policies VALUES (?,?)", (key, value))
    return key


def intent(db, relative, sha, signature, policy_id, destination, metrics, reasons, source_paths=None):
    with db:
        cursor = db.execute("""
            INSERT INTO processing_records(relative_path,sha256,signature,policy_id,destination,metrics,reasons,source_paths,state)
            VALUES (?,?,?,?,?,?,?,?,'pending')
        """, (relative, sha, encode(signature), policy_id, destination, encode(metrics), encode(reasons),
              encode(source_paths) if source_paths else None))
    return cursor.lastrowid


def finish(db, record_id, error=None):
    with db:
        db.execute("""UPDATE processing_records SET
                   state=CASE WHEN ? IS NOT NULL THEN 'error' WHEN destination='input' THEN 'kept' ELSE 'moved' END,
                   error=?,
                   finished_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?""",
                   (error, error, record_id))


def input_error(db, relative, policy_id, message):
    with db:
        db.execute("""INSERT INTO processing_records(relative_path,policy_id,state,error,finished_at)
                   VALUES (?,?,'error',?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))""", (relative, policy_id, message))
