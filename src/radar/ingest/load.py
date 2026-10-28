"""Incremental loader: landing files → raw_event.

The landing files stand in for webhook queues and exports. Each line is {"arrived_at", "body"} in arrival order. A run
reads everything that has arrived before the tenant's clock, starting from where the previous run stopped, so running
it twice for the same clock changes nothing. Redelivered records collide on the natural key and are counted, not
stored twice.
"""

from __future__ import annotations

import json
import sqlite3

from radar import timeutil
from radar.config import settings
from radar.db import tx
from radar.ingest.sources import PARSERS, SOURCES, Malformed


def ingest_tenant(conn: sqlite3.Connection, tenant_id: str, until: str, run_id: int) -> dict:
    stats: dict[str, dict[str, int]] = {}
    for source in SOURCES:
        path = settings.landing_dir / tenant_id / f"{source}.jsonl"
        if not path.exists():
            continue
        cur = conn.execute("SELECT byte_offset, lines_read FROM ingest_cursor WHERE tenant_id=? AND source=?",
                           (tenant_id, source)).fetchone()
        offset, lines_read = (cur["byte_offset"], cur["lines_read"]) if cur else (0, 0)
        rows: list[tuple] = []
        ingested_at = timeutil.now()
        bad: list[tuple] = []
        parse = PARSERS[source]
        with open(path, "rb") as f:
            f.seek(offset)
            while True:
                line = f.readline()
                if not line.endswith(b"\n"):
                    break  # end of file, or a line still being written: pick it up next run
                try:
                    rec = json.loads(line)
                    arrived, body = rec["arrived_at"], rec["body"]
                except (ValueError, KeyError, TypeError) as e:
                    lines_read += 1
                    offset = f.tell()
                    bad.append((tenant_id, source, lines_read, None, f"unreadable line: {type(e).__name__}",
                                line.decode("utf-8", "replace")[:2000], run_id))
                    continue
                if arrived >= until:
                    break  # not arrived yet as of this run's clock
                lines_read += 1
                offset = f.tell()
                try:
                    p = parse(body)
                except (Malformed, ValueError, KeyError, TypeError) as e:
                    bad.append((tenant_id, source, lines_read, arrived, str(e)[:200],
                                line.decode("utf-8", "replace")[:2000], run_id))
                    continue
                rows.append((tenant_id, source, p.source_key, p.entity_key, p.occurred_at, arrived, ingested_at, run_id,
                             json.dumps(body, separators=(",", ":"))))
        with tx(conn):
            inserted = conn.executemany(
                "INSERT OR IGNORE INTO raw_event (tenant_id, source, source_key, entity_key, occurred_at, arrived_at,"
                " ingested_at, run_id, body) VALUES (?,?,?,?,?,?,?,?,?)", rows).rowcount
            conn.executemany("INSERT INTO quarantine (tenant_id, source, line_no, arrived_at, reason, raw_line, run_id)"
                             " VALUES (?,?,?,?,?,?,?)", bad)
            conn.execute("INSERT INTO ingest_cursor VALUES (?,?,?,?) ON CONFLICT (tenant_id, source) DO UPDATE SET"
                         " byte_offset=excluded.byte_offset, lines_read=excluded.lines_read",
                         (tenant_id, source, offset, lines_read))
        stats[source] = {"read": len(rows) + len(bad), "inserted": inserted, "duplicates": len(rows) - inserted,
                         "quarantined": len(bad)}
    return stats
