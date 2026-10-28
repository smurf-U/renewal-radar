"""One run for one tenant: load, match, score, draft and alert CSMs, recorded in the `run` table.

Each step is safe to repeat for the same clock (ingestion has a cursor and natural-key dedupe; resolution only touches
pending and parked records), so a crashed run is recovered by running again.
"""

from __future__ import annotations

import json
import sqlite3
import time
import traceback

from radar import timeutil
from radar.config import settings
from radar.db import tx
from radar.drafts import create_drafts
from radar.ingest.load import ingest_tenant
from radar.ingest.resolve import load_salesforce, rebuild_identity, resolve_events
from radar.notify import notify_csms
from radar.score import score_tenant


def register_tenants(conn: sqlite3.Connection) -> list[str]:
    spec = json.loads((settings.landing_dir / "tenants.json").read_text())
    clock = timeutil.day_start(settings.clock_start)
    with tx(conn):
        for t in spec["tenants"]:
            conn.execute("INSERT INTO tenant (tenant_id, name, email_domain, clock) VALUES (?,?,?,?)"
                         " ON CONFLICT (tenant_id) DO UPDATE SET name=excluded.name,"
                         " email_domain=excluded.email_domain",
                         (t["id"], t["name"], t["email_domain"], clock))
    return [t["id"] for t in spec["tenants"]]


def run_tenant(conn: sqlite3.Connection, tenant_id: str, trigger: str) -> dict:
    clock = conn.execute("SELECT clock FROM tenant WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
    run_id = conn.execute("INSERT INTO run (tenant_id, trigger, clock, started_at, status) VALUES (?,?,?,?, 'running')",
                          (tenant_id, trigger, clock, timeutil.now())).lastrowid
    stats: dict[str, dict] = {}

    def step(name: str, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        stats[name] = {"result": out, "seconds": round(time.perf_counter() - t0, 2)}
        return out

    try:
        step("ingest", ingest_tenant, conn, tenant_id, clock, run_id)
        step("salesforce", load_salesforce, conn, tenant_id)
        ident = step("identity", rebuild_identity, conn, tenant_id)
        stats["identity"]["result"] = {"aliases": len(ident.alias), "keys": len(ident.keys),
                                       "conflicts": ident.conflicts}
        step("resolve", resolve_events, conn, tenant_id, ident)
        scored = step("score", score_tenant, conn, tenant_id, run_id, clock)
        stats["score"]["result"] = {**scored, "newly_red": len(scored["newly_red"])}
        step("drafts", create_drafts, conn, tenant_id, run_id, clock, scored["newly_red"])
        step("notify", notify_csms, conn, tenant_id, run_id, clock, scored["newly_red"])
        status, error = "ok", None
    except Exception:  # any failure must still be recorded on the run, never lost
        status, error = "failed", traceback.format_exc()
    conn.execute("UPDATE run SET finished_at=?, status=?, stats=?, error=? WHERE run_id=?",
                 (timeutil.now(), status, json.dumps(stats, default=str), error, run_id))
    return {"run_id": run_id, "tenant": tenant_id, "clock": clock, "status": status, "stats": stats, "error": error}
