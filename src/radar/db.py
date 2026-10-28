"""SQLite storage.

Every table carries `tenant_id`, and every index leads with it, so a query that forgets the tenant filter is both wrong
and slow. Timestamps are stored as UTC ISO-8601 strings ("2026-10-05T00:00:00Z"), which sort and compare correctly as
text. Two time columns matter everywhere: when something happened (`occurred_at`) and when the system could first have
known it (`arrived_at` / `available_at`). Point-in-time features filter on the second.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from radar.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant (
    tenant_id    TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email_domain TEXT NOT NULL,   -- the tenant's own domain: their CSMs, never a customer
    clock        TEXT NOT NULL    -- the system's "now" for this tenant; advanced by the agent
);

CREATE TABLE IF NOT EXISTS run (
    run_id      INTEGER PRIMARY KEY,
    tenant_id   TEXT NOT NULL REFERENCES tenant,
    trigger     TEXT NOT NULL,    -- schedule | cli
    clock       TEXT NOT NULL,    -- as-of time this run computed for
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL,    -- running | ok | failed
    stats       TEXT,             -- JSON: per-step counts and timings
    error       TEXT
);
CREATE INDEX IF NOT EXISTS run_by_tenant ON run (tenant_id, run_id);

-- Landing files are read incrementally; the cursor makes re-running ingestion a no-op.
CREATE TABLE IF NOT EXISTS ingest_cursor (
    tenant_id   TEXT NOT NULL,
    source      TEXT NOT NULL,
    byte_offset INTEGER NOT NULL,
    lines_read  INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, source)
);

-- Bronze: the record exactly as received. Append-only; everything downstream can be rebuilt from here.
CREATE TABLE IF NOT EXISTS raw_event (
    raw_id       INTEGER PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    source       TEXT NOT NULL,
    source_key   TEXT NOT NULL,   -- natural dedupe key; a redelivered record collides here
    entity_key   TEXT,            -- what the record describes; later records for an entity supersede earlier ones
    occurred_at  TEXT,
    arrived_at   TEXT NOT NULL,   -- reached our boundary (webhook delivered, export landed): what features filter on
    ingested_at  TEXT NOT NULL,   -- written by our loader: operational lag only, never used by features
    run_id       INTEGER NOT NULL,
    body         TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | resolved | parked | unattributable
    note         TEXT,            -- why parked / unattributable
    attempts     INTEGER NOT NULL DEFAULT 0,
    UNIQUE (tenant_id, source, source_key)
);
CREATE INDEX IF NOT EXISTS raw_event_by_status ON raw_event (tenant_id, status, source);

CREATE TABLE IF NOT EXISTS quarantine (
    q_id        INTEGER PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    source      TEXT NOT NULL,
    line_no     INTEGER NOT NULL,
    arrived_at  TEXT,
    reason      TEXT NOT NULL,
    raw_line    TEXT NOT NULL,
    run_id      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS quarantine_by_tenant ON quarantine (tenant_id, source);

-- Salesforce is state, not events: keep every version so features can ask "what did we know on date X".
CREATE TABLE IF NOT EXISTS sf_account_version (
    tenant_id      TEXT NOT NULL,
    sfdc_id        TEXT NOT NULL,
    last_modified  TEXT NOT NULL,
    arrived_at     TEXT NOT NULL,
    raw_id         INTEGER NOT NULL,
    name           TEXT NOT NULL,
    domain         TEXT,
    alias_domains  TEXT,          -- JSON list
    stripe_id      TEXT,
    workspace_id   TEXT,
    owner_email    TEXT,
    segment        TEXT,
    seats          INTEGER,
    arr            REAL,
    plan           TEXT,
    status         TEXT,
    customer_since TEXT,
    created_at     TEXT,
    is_test        INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, sfdc_id, last_modified)
);

CREATE TABLE IF NOT EXISTS sf_contact_version (
    tenant_id     TEXT NOT NULL,
    contact_id    TEXT NOT NULL,
    last_modified TEXT NOT NULL,
    arrived_at    TEXT NOT NULL,
    raw_id        INTEGER NOT NULL,
    sfdc_account  TEXT NOT NULL,
    email         TEXT,
    title         TEXT,
    is_champion   INTEGER NOT NULL,
    inactive      INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, contact_id, last_modified)
);

CREATE TABLE IF NOT EXISTS sf_opportunity_version (
    tenant_id     TEXT NOT NULL,
    opp_id        TEXT NOT NULL,
    last_modified TEXT NOT NULL,
    arrived_at    TEXT NOT NULL,
    raw_id        INTEGER NOT NULL,
    sfdc_account  TEXT NOT NULL,
    stage         TEXT NOT NULL,
    close_date    TEXT NOT NULL,
    amount        REAL,
    is_closed     INTEGER NOT NULL,
    is_won        INTEGER NOT NULL,
    loss_reason   TEXT,
    PRIMARY KEY (tenant_id, opp_id, last_modified)
);

-- Identity: every Salesforce id (including duplicates) maps to one canonical account.
CREATE TABLE IF NOT EXISTS account_alias (
    tenant_id  TEXT NOT NULL,
    sfdc_id    TEXT NOT NULL,
    account_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, sfdc_id)
);

-- Current view of each canonical account, rebuilt every run from the latest known Salesforce version.
CREATE TABLE IF NOT EXISTS account (
    tenant_id      TEXT NOT NULL,
    account_id     TEXT NOT NULL,
    name           TEXT NOT NULL,
    domain         TEXT,
    owner_email    TEXT,
    segment        TEXT,
    seats          INTEGER,
    arr            REAL,
    plan           TEXT,
    status         TEXT,
    customer_since TEXT,
    is_test        INTEGER NOT NULL,
    merged_ids     TEXT NOT NULL,  -- JSON list of duplicate Salesforce ids folded into this account
    PRIMARY KEY (tenant_id, account_id)
);
CREATE INDEX IF NOT EXISTS account_by_owner ON account (tenant_id, owner_email);

-- Silver: one typed fact per account from the event sources (Zendesk, Gmail, Stripe, product).
CREATE TABLE IF NOT EXISTS signal (
    signal_id    INTEGER PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    account_id   TEXT NOT NULL,
    kind         TEXT NOT NULL,
    occurred_at  TEXT NOT NULL,
    available_at TEXT NOT NULL,   -- max(arrival, arrival of the identity key that let us attribute it)
    entity_key   TEXT,
    num          REAL,
    attrs        TEXT,            -- JSON
    matched_by   TEXT NOT NULL,   -- which identity key attributed it: workspace_id | stripe_id | contact_email | domain
    raw_id       INTEGER NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS signal_by_account ON signal (tenant_id, account_id, kind, occurred_at);
CREATE INDEX IF NOT EXISTS signal_by_kind ON signal (tenant_id, kind, available_at);

-- A fitted model, stored as readable JSON (coefficients, scaling, feature list), not as a pickle.
CREATE TABLE IF NOT EXISTS model_version (
    model_id    INTEGER PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    trained_at  TEXT NOT NULL,    -- wall clock
    clock       TEXT NOT NULL,    -- the system's as-of time when trained: no label after this was visible
    params      TEXT NOT NULL,    -- JSON: features, means, stds, coefficients, intercept
    training    TEXT NOT NULL,    -- JSON: snapshot dates, rows, churn rate
    status      TEXT NOT NULL DEFAULT 'active',  -- active | rejected (a weekly retrain that failed the gate)
    gate        TEXT              -- JSON: the validation that decided status (null for a first or manual train)
);
CREATE INDEX IF NOT EXISTS model_by_tenant ON model_version (tenant_id, model_id);

-- One row per account per scored as-of time. Never updated: the history shows when an account turned red.
CREATE TABLE IF NOT EXISTS score (
    tenant_id     TEXT NOT NULL,
    account_id    TEXT NOT NULL,
    as_of         TEXT NOT NULL,
    run_id        INTEGER NOT NULL,
    model_id      INTEGER NOT NULL,
    owner_email   TEXT,
    p_churn       REAL NOT NULL,
    band          TEXT NOT NULL,
    rank_for_csm  INTEGER NOT NULL,
    reasons       TEXT NOT NULL,  -- JSON: top reasons shown on the worklist
    features      TEXT NOT NULL,  -- JSON: every feature value
    contributions TEXT NOT NULL,  -- JSON: every feature's share of the score (log-odds)
    lineage       TEXT NOT NULL,  -- JSON: feature → signal ids it counted
    changes       TEXT,           -- JSON: what changed since the score a week earlier (null on first score)
    PRIMARY KEY (tenant_id, account_id, as_of)
);
CREATE INDEX IF NOT EXISTS score_by_run ON score (tenant_id, as_of, owner_email, rank_for_csm);

CREATE TABLE IF NOT EXISTS draft (
    draft_id    INTEGER PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    account_id  TEXT NOT NULL,
    as_of       TEXT NOT NULL,    -- the score this draft was written from
    run_id      INTEGER NOT NULL,
    to_email    TEXT,
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    generator   TEXT NOT NULL,    -- llm | template
    inputs      TEXT NOT NULL,    -- JSON: exactly what the writer was given
    status      TEXT NOT NULL,    -- pending | approved | dismissed
    decided_at  TEXT,
    decided_by  TEXT,
    dismiss_reason TEXT           -- the CSM's reason for dismissing: feedback on the model's reds
);
CREATE INDEX IF NOT EXISTS draft_by_status ON draft (tenant_id, status, account_id);

-- One alert per CSM per as-of date, listing their accounts that newly turned red. Sent by SMTP when configured,
-- otherwise stored ('stored') so the alert is still visible and traceable.
CREATE TABLE IF NOT EXISTS notification (
    notification_id INTEGER PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    as_of       TEXT NOT NULL,
    run_id      INTEGER NOT NULL,
    to_email    TEXT NOT NULL,    -- the CSM, never the customer
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    account_ids TEXT NOT NULL,    -- JSON list
    channel     TEXT NOT NULL,    -- smtp | stored
    created_at  TEXT NOT NULL,
    sent_at     TEXT,
    error       TEXT,
    UNIQUE (tenant_id, as_of, to_email)
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Autocommit mode; write paths open explicit transactions with `tx`.
    conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # the web app keeps reading while the worker writes
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


@contextmanager
def tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
