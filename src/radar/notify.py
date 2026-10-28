"""Alert each CSM when accounts in their book newly turn red, so nothing slips even on a day they don't open the app.

One email per CSM per run, never one per account, and never to the customer: it lists each account with what the
system computed (probability, reasons, what changed) and links to the account page where the draft waits for review.
With no SMTP server configured the alert is stored instead, and shown in the app. A failed send is recorded on the
alert and never fails the run.
"""

from __future__ import annotations

import json
import logging
import smtplib
import sqlite3
from collections import defaultdict
from email.message import EmailMessage

from radar import timeutil
from radar.config import settings
from radar.db import tx

log = logging.getLogger(__name__)


def _compose(conn: sqlite3.Connection, tenant_id: str, as_of: str, account_ids: list[str]) -> tuple[str, str]:
    q = ",".join("?" * len(account_ids))
    rows = conn.execute(
        f"SELECT s.account_id, a.name, s.p_churn, s.reasons, s.changes FROM score s JOIN account a"
        f" ON a.tenant_id=s.tenant_id AND a.account_id=s.account_id WHERE s.tenant_id=? AND s.as_of=?"
        f" AND s.account_id IN ({q}) ORDER BY s.p_churn DESC", (tenant_id, as_of, *account_ids)).fetchall()
    n = len(rows)
    subject = f"{n} account{'' if n == 1 else 's'} turned red in your book ({as_of[:10]})"
    lines = [f"These accounts crossed into red on {as_of[:10]}. Nothing has been sent to the customers.", ""]
    for r in rows:
        lines.append(f"* {r['name']}: {r['p_churn']:.0%} chance of churning in the next 90 days")
        reasons = [x["text"] for x in json.loads(r["reasons"])]
        if reasons:
            lines.append(f"  Why: {'; '.join(reasons)}")
        drivers = (json.loads(r["changes"] or "null") or {}).get("drivers") or []
        if drivers:
            lines.append(f"  Changed: {drivers[0]['text']}")
        lines.append(f"  Evidence and draft: {settings.base_url}/accounts/{r['account_id']}")
        lines.append("")
    lines.append(f"Review the drafts: {settings.base_url}/drafts")
    return subject, "\n".join(lines)


def _send(to: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = settings.smtp_from, to, subject
    msg.set_content(body)
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as smtp:
        if settings.smtp_port == 587:
            smtp.starttls()
        if settings.smtp_user:
            smtp.login(settings.smtp_user, settings.smtp_password)
        smtp.send_message(msg)


def notify_csms(conn: sqlite3.Connection, tenant_id: str, run_id: int, as_of: str, account_ids: list[str]) -> dict:
    if not account_ids:
        return {"notified": 0}
    q = ",".join("?" * len(account_ids))
    by_csm: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(f"SELECT account_id, owner_email FROM account WHERE tenant_id=? AND account_id IN ({q})",
                          (tenant_id, *account_ids)):
        if r["owner_email"]:
            by_csm[r["owner_email"]].append(r["account_id"])
    out = {"notified": 0, "already_notified": 0, "failed": 0}
    for csm, accts in sorted(by_csm.items()):
        if conn.execute("SELECT 1 FROM notification WHERE tenant_id=? AND as_of=? AND to_email=?",
                        (tenant_id, as_of, csm)).fetchone():
            out["already_notified"] += 1
            continue
        subject, body = _compose(conn, tenant_id, as_of, accts)
        channel, sent_at, error = "stored", None, None
        if settings.smtp_host:
            channel = "smtp"
            try:
                _send(csm, subject, body)
                sent_at = timeutil.now()
            except (smtplib.SMTPException, OSError) as e:
                error = f"{type(e).__name__}: {e}"[:500]
                log.warning("alert to %s failed: %s", csm, error)
                out["failed"] += 1
        with tx(conn):
            conn.execute("INSERT OR IGNORE INTO notification (tenant_id, as_of, run_id, to_email, subject, body,"
                         " account_ids, channel, created_at, sent_at, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (tenant_id, as_of, run_id, csm, subject, body, json.dumps(accts), channel, timeutil.now(),
                          sent_at, error))
        out["notified"] += 1
    return out
