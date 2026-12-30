"""Local SQLite persistence for HireSense recruiter workflows.

Stores candidate metadata and evaluation summaries, not uploaded resume files.
This is suitable for a local academic prototype, not a production multi-user HR system.
"""
from pathlib import Path
import os
import re
import sqlite3
from datetime import datetime, timezone

import security

# HIRESENSE_DATA_DIR moves the database and key, e.g. to a Docker volume.
DB_PATH = Path(os.environ.get("HIRESENSE_DATA_DIR") or Path(__file__).resolve().parent) / "hiresense.db"
PRIVATE_FIELDS = ("notes", "interview_at", "interviewer_feedback", "scorecard_notes")

def connect():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA secure_delete = ON")  # overwrite deleted data
    return conn

def init_db():
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            required_skills TEXT NOT NULL DEFAULT '',
            minimum_years REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_key TEXT NOT NULL,
            display_name TEXT NOT NULL,
            job_id TEXT NOT NULL,
            fit_score REAL NOT NULL DEFAULT 0,
            matched_skills TEXT NOT NULL DEFAULT '',
            missing_skills TEXT NOT NULL DEFAULT '',
            experience_years REAL NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'New',
            notes TEXT NOT NULL DEFAULT '',
            interview_at TEXT NOT NULL DEFAULT '',
            interviewer_feedback TEXT NOT NULL DEFAULT '',
            scorecard_json TEXT NOT NULL DEFAULT '{}',
            scorecard_score REAL NOT NULL DEFAULT 0,
            scorecard_notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(candidate_key, job_id),
            FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_candidates_job_status ON candidates(job_id, status);
        """)
        # Backward-compatible migration for databases created by earlier versions.
        existing = {row[1] for row in con.execute("PRAGMA table_info(candidates)")}
        if "scorecard_json" not in existing:
            con.execute("ALTER TABLE candidates ADD COLUMN scorecard_json TEXT NOT NULL DEFAULT '{}'")
        if "scorecard_score" not in existing:
            con.execute("ALTER TABLE candidates ADD COLUMN scorecard_score REAL NOT NULL DEFAULT 0")
        if "scorecard_notes" not in existing:
            con.execute("ALTER TABLE candidates ADD COLUMN scorecard_notes TEXT NOT NULL DEFAULT ''")
        con.commit()
    _encrypt_old_rows()

def _encrypt_old_rows():
    """Encrypt notes saved as plain text by earlier versions."""
    changed = False
    with connect() as con:
        for row in con.execute(f"SELECT id, {', '.join(PRIVATE_FIELDS)} FROM candidates").fetchall():
            for field in PRIVATE_FIELDS:
                if row[field] and not row[field].startswith(security.PREFIX):
                    con.execute(f"UPDATE candidates SET {field}=? WHERE id=?",
                                (security.encrypt(row[field], DB_PATH), row["id"]))
                    changed = True
    if changed:
        with connect() as con:
            con.execute("VACUUM")

def list_jobs():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY created_at DESC")]

def save_job(job_id, title, description, required_skills, minimum_years):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        con.execute("""INSERT INTO jobs(job_id,title,description,required_skills,minimum_years,created_at)
        VALUES(?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET title=excluded.title,
        description=excluded.description, required_skills=excluded.required_skills,
        minimum_years=excluded.minimum_years""",
        (job_id.strip(), title.strip(), description.strip(), required_skills.strip(), float(minimum_years), now))
        con.commit()

def delete_job(job_id):
    with connect() as con:
        con.execute("DELETE FROM candidates WHERE job_id=?", (job_id,))
        con.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
        con.commit()

def candidate_key_for(file_stem, text):
    """Identify a candidate by email if present, otherwise by resume content.

    File names are not unique: two people can both upload "resume.pdf".
    Only a keyed hash is stored, never the email or the text.
    """
    email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", str(text or ""))
    if email:
        return "email-" + security.keyed_hash(email.group(0).lower(), DB_PATH)
    return f"{file_stem}-{security.keyed_hash(' '.join(str(text or '').split()), DB_PATH)}"

def save_candidate(candidate_key, display_name, job_id, fit_score, matched_skills,
                   missing_skills, experience_years):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        con.execute("""INSERT INTO candidates
        (candidate_key,display_name,job_id,fit_score,matched_skills,missing_skills,
         experience_years,status,created_at,updated_at)
        VALUES(?,?,?,?,?,?,?,'New',?,?)
        ON CONFLICT(candidate_key,job_id) DO UPDATE SET
        display_name=excluded.display_name, fit_score=excluded.fit_score,
        matched_skills=excluded.matched_skills, missing_skills=excluded.missing_skills,
        experience_years=excluded.experience_years, updated_at=excluded.updated_at""",
        (candidate_key, display_name, job_id, float(fit_score), matched_skills,
         missing_skills, float(experience_years), now, now))
        con.commit()

def list_candidates(job_id=None):
    query = """SELECT c.*, j.title AS job_title FROM candidates c
               LEFT JOIN jobs j ON j.job_id=c.job_id"""
    args = ()
    if job_id:
        query += " WHERE c.job_id=?"
        args = (job_id,)
    query += " ORDER BY c.fit_score DESC, c.updated_at DESC"
    with connect() as con:
        rows = [dict(r) for r in con.execute(query, args)]
    for row in rows:
        for field in PRIVATE_FIELDS:
            row[field] = security.decrypt(row[field], DB_PATH)
    return rows

def update_candidate(candidate_id, status, notes="", interview_at="", feedback=""):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        con.execute("""UPDATE candidates SET status=?, notes=?, interview_at=?,
        interviewer_feedback=?, updated_at=? WHERE id=?""",
        (status, *(security.encrypt(v, DB_PATH) for v in (notes, interview_at, feedback)),
         now, int(candidate_id)))
        con.commit()

def delete_candidate(candidate_id):
    with connect() as con:
        con.execute("DELETE FROM candidates WHERE id=?", (int(candidate_id),))
        con.commit()


def save_scorecard(candidate_id, ratings, evidence_notes=""):
    """Persist structured interview ratings (1=limited evidence, 5=strong evidence)."""
    import json
    if not isinstance(ratings, dict) or not ratings:
        raise ValueError("At least one scorecard criterion is required")
    clean = {}
    for key, value in ratings.items():
        score = int(value)
        if score < 1 or score > 5:
            raise ValueError("Each rating must be between 1 and 5")
        clean[str(key)] = score
    average = round(sum(clean.values()) / len(clean), 2)
    with connect() as con:
        con.execute(
            "UPDATE candidates SET scorecard_json=?, scorecard_score=?, "
            "scorecard_notes=?, updated_at=? WHERE id=?",
            (json.dumps(clean, ensure_ascii=False), average, security.encrypt(evidence_notes, DB_PATH),
             datetime.now(timezone.utc).isoformat(), int(candidate_id))
        )
        con.commit()
    return average
