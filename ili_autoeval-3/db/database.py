"""
db/database.py — SQLite persistence layer. Auto-creates tables on import.
Uses Python stdlib sqlite3 only; no ORM.
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
from datetime import datetime
from typing import Any

import sys, os
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import DB_PATH

_DB = pathlib.Path(DB_PATH)


def _get_conn() -> sqlite3.Connection:
    _DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB))
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id       TEXT PRIMARY KEY,
            filename     TEXT NOT NULL,
            engineer_id  TEXT,
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
            row_count    INTEGER,
            phase1_done  INTEGER DEFAULT 0,
            phase2_done  INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS phase1_flags (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          TEXT,
            log_dist_ft     REAL,
            component_type  TEXT,
            pipe_length_ft  REAL,
            mag_value       REAL,
            wt_a_in         REAL,
            rule_ids        TEXT,
            rule_descs      TEXT,
            severity        TEXT,
            predicted_type  TEXT,
            classifier_conf REAL,
            explanation     TEXT
        );

        CREATE TABLE IF NOT EXISTS phase1_decisions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          TEXT,
            log_dist_ft     REAL,
            type_original   TEXT,
            type_final      TEXT,
            decision        TEXT,
            engineer_note   TEXT,
            engineer_id     TEXT,
            timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS phase2_predictions (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id              TEXT,
            log_dist_ft         REAL,
            component_type      TEXT,
            component_class     TEXT,
            wt_a_in             REAL,
            wt_predicted_in     REAL,
            wt_smoothed_in      REAL,
            confidence          REAL,
            hmm_corrected       INTEGER DEFAULT 0,
            velocity_excursion  INTEGER DEFAULT 0,
            lrc_excursion       INTEGER DEFAULT 0,
            mag_unreliable      INTEGER DEFAULT 0,
            flag_for_review     INTEGER DEFAULT 0,
            flag_reason         TEXT,
            explanation         TEXT,
            shap_top3           TEXT
        );

        CREATE TABLE IF NOT EXISTS phase2_decisions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          TEXT,
            log_dist_ft     REAL,
            wt_a_original   REAL,
            wt_predicted    REAL,
            wt_final        REAL,
            decision        TEXT,
            engineer_note   TEXT,
            engineer_id     TEXT,
            timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS label_issues (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id              TEXT,
            log_dist_ft         REAL,
            wt_a_in             REAL,
            cleanlab_confidence REAL,
            status              TEXT DEFAULT 'pending'
        );
        """)


_init_db()


# ── Run management ────────────────────────────────────────────────────

def create_run(run_id: str, filename: str, engineer_id: str, row_count: int) -> None:
    with _get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, filename, engineer_id, row_count) "
            "VALUES (?, ?, ?, ?)",
            (run_id, filename, engineer_id, row_count),
        )


def get_run(run_id: str) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
    return dict(row) if row else None


def mark_phase_done(run_id: str, phase: int) -> None:
    col = f'phase{phase}_done'
    with _get_conn() as conn:
        conn.execute(f"UPDATE runs SET {col}=1 WHERE run_id=?", (run_id,))


# ── Phase 1 ───────────────────────────────────────────────────────────

def save_phase1_flags(run_id: str, flags: list[dict]) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM phase1_flags WHERE run_id=?", (run_id,))
        conn.executemany(
            """INSERT INTO phase1_flags
               (run_id, log_dist_ft, component_type, pipe_length_ft, mag_value,
                wt_a_in, rule_ids, rule_descs, severity, predicted_type,
                classifier_conf, explanation)
               VALUES (:run_id,:log_dist_ft,:component_type,:pipe_length_ft,
                       :mag_value,:wt_a_in,:rule_ids,:rule_descs,:severity,
                       :predicted_type,:classifier_conf,:explanation)""",
            [{**f, 'run_id': run_id} for f in flags],
        )


def save_phase1_decision(
    run_id: str,
    log_dist_ft: float,
    type_original: str,
    type_final: str,
    decision: str,
    engineer_note: str,
    engineer_id: str,
) -> None:
    with _get_conn() as conn:
        conn.execute(
            """INSERT INTO phase1_decisions
               (run_id, log_dist_ft, type_original, type_final, decision,
                engineer_note, engineer_id, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, log_dist_ft, type_original, type_final, decision,
             engineer_note, engineer_id, datetime.now().isoformat()),
        )


def get_phase1_review_queue(run_id: str) -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT f.*, d.decision, d.type_final, d.engineer_note
               FROM phase1_flags f
               LEFT JOIN phase1_decisions d
                 ON f.run_id=d.run_id AND f.log_dist_ft=d.log_dist_ft
               WHERE f.run_id=?
               ORDER BY f.log_dist_ft""",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_phase1_pending_count(run_id: str) -> int:
    with _get_conn() as conn:
        row = conn.execute(
            """SELECT COUNT(*) as cnt FROM phase1_flags f
               WHERE f.run_id=?
               AND NOT EXISTS (
                 SELECT 1 FROM phase1_decisions d
                 WHERE d.run_id=f.run_id AND d.log_dist_ft=f.log_dist_ft
               )""",
            (run_id,),
        ).fetchone()
    return int(row['cnt']) if row else 0


# ── Phase 2 ───────────────────────────────────────────────────────────

def save_phase2_predictions(run_id: str, predictions: list[dict]) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM phase2_predictions WHERE run_id=?", (run_id,))
        conn.executemany(
            """INSERT INTO phase2_predictions
               (run_id, log_dist_ft, component_type, component_class,
                wt_a_in, wt_predicted_in, wt_smoothed_in, confidence,
                hmm_corrected, velocity_excursion, lrc_excursion, mag_unreliable,
                flag_for_review, flag_reason, explanation, shap_top3)
               VALUES (:run_id,:log_dist_ft,:component_type,:component_class,
                       :wt_a_in,:wt_predicted_in,:wt_smoothed_in,:confidence,
                       :hmm_corrected,:velocity_excursion,:lrc_excursion,
                       :mag_unreliable,:flag_for_review,:flag_reason,
                       :explanation,:shap_top3)""",
            [{**p, 'run_id': run_id} for p in predictions],
        )


def save_phase2_decision(
    run_id: str,
    log_dist_ft: float,
    wt_a_original: float,
    wt_predicted: float,
    wt_final: float,
    decision: str,
    engineer_note: str,
    engineer_id: str,
) -> None:
    with _get_conn() as conn:
        conn.execute(
            """INSERT INTO phase2_decisions
               (run_id, log_dist_ft, wt_a_original, wt_predicted, wt_final,
                decision, engineer_note, engineer_id, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, log_dist_ft, wt_a_original, wt_predicted, wt_final,
             decision, engineer_note, engineer_id, datetime.now().isoformat()),
        )


def get_phase2_review_queue(run_id: str) -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT p.*, d.decision, d.wt_final, d.engineer_note
               FROM phase2_predictions p
               LEFT JOIN phase2_decisions d
                 ON p.run_id=d.run_id AND p.log_dist_ft=d.log_dist_ft
               WHERE p.run_id=? AND p.flag_for_review=1
               ORDER BY p.confidence ASC""",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_phase2_pending_count(run_id: str) -> int:
    with _get_conn() as conn:
        row = conn.execute(
            """SELECT COUNT(*) as cnt FROM phase2_predictions p
               WHERE p.run_id=? AND p.flag_for_review=1
               AND NOT EXISTS (
                 SELECT 1 FROM phase2_decisions d
                 WHERE d.run_id=p.run_id AND d.log_dist_ft=p.log_dist_ft
               )""",
            (run_id,),
        ).fetchone()
    return int(row['cnt']) if row else 0


def save_label_issues(run_id: str, issues: list[dict]) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM label_issues WHERE run_id=?", (run_id,))
        conn.executemany(
            """INSERT INTO label_issues
               (run_id, log_dist_ft, wt_a_in, cleanlab_confidence)
               VALUES (:run_id, :log_dist_ft, :wt_a_in, :cleanlab_confidence)""",
            [{**i, 'run_id': run_id} for i in issues],
        )


def update_label_issue(run_id: str, log_dist_ft: float, status: str) -> None:
    with _get_conn() as conn:
        conn.execute(
            "UPDATE label_issues SET status=? WHERE run_id=? AND log_dist_ft=?",
            (status, run_id, log_dist_ft),
        )
