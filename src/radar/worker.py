"""The unattended agent: runs the pipeline for every tenant on a fixed interval, with no human trigger.

Each tick, per tenant: if the last run at the current clock succeeded, move the clock forward; then run. A failed run
leaves the clock where it was, so the next tick retries the same day. In the demo the clock is simulated (one day per
tick, until the data ends); with `RADAR_CLOCK_STEP_DAYS=0` it follows the wall clock instead.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import timedelta

from radar import timeutil
from radar.config import settings
from radar.pipeline import register_tenants, run_tenant

log = logging.getLogger(__name__)


def next_clock(conn: sqlite3.Connection, tenant_id: str) -> str | None:
    """The clock this tick should run at, or None if there is nothing new to do."""
    clock = conn.execute("SELECT clock FROM tenant WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
    done = conn.execute("SELECT 1 FROM run WHERE tenant_id=? AND clock=? AND status='ok' LIMIT 1",
                        (tenant_id, clock)).fetchone()
    if not done:
        return clock
    if settings.clock_step_days == 0:
        today = timeutil.day_start(timeutil.parse_iso(timeutil.now()).date())
        return today if today > clock else None
    nxt = timeutil.parse_iso(clock) + timedelta(days=settings.clock_step_days)
    return timeutil.iso(nxt) if nxt.date() <= settings.sim_end else None


def tick(conn: sqlite3.Connection) -> list[dict]:
    results = []
    for tenant_id in register_tenants(conn):
        clock = next_clock(conn, tenant_id)
        if clock is None:
            continue
        conn.execute("UPDATE tenant SET clock=? WHERE tenant_id=?", (clock, tenant_id))
        out = run_tenant(conn, tenant_id, trigger="schedule")
        log.info("%s %s %s", tenant_id, clock, out["status"])
        results.append(out)
    return results


def run_forever(conn: sqlite3.Connection) -> None:
    while True:
        try:
            tick(conn)
        except Exception:  # one bad tick must not stop the agent; the run table records per-tenant failures
            log.exception("tick failed")
        time.sleep(settings.worker_interval_seconds)
