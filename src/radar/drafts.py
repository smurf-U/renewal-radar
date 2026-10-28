"""Outreach drafts for accounts that just turned red. Never sent: a CSM approves or dismisses each one, and a
dismissal records why.

The writer only sees what the system computed (the account's top reasons, its recent ticket subjects, renewal date)
and the draft stores exactly those inputs, so a CSM can see what it was written from. Claude writes the draft when an
API key is configured; otherwise, or if the call fails or is refused, a plain template does. Either way the email
must not mention scores or risk: the customer should read a helpful check-in, not "our model thinks you're leaving".
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3

import anthropic

from radar import timeutil
from radar.config import settings
from radar.db import tx

log = logging.getLogger(__name__)

# Why a CSM dismissed a draft. Stored with the draft and summed per model, so false reds are visible as feedback.
DISMISS_REASONS = {
    "not_at_risk": "Account is not at risk",
    "already_in_contact": "Already in contact with them",
    "wrong_reasons": "The reasons given are wrong",
    "other": "Other",
}

SYSTEM = """You write short check-in emails from a Customer Success Manager (CSM) to a contact at a customer account.
The CSM will review and edit the draft before sending it.

Rules:
- Use only the facts given. Do not invent product features, numbers, names or events.
- Never mention risk, scores, churn, models or that the customer was flagged. The email should read as a helpful,
  specific check-in from someone who has been paying attention.
- Refer to concrete facts where they help (recent support issues, low adoption, upcoming renewal) and offer one clear
  next step, such as a short call.
- At most 120 words in the body. Plain text. End with "Best," and then "[Your name]" on its own line: the CSM
  signs it themselves."""

SCHEMA = {
    "type": "object",
    "properties": {"subject": {"type": "string"}, "body": {"type": "string"}},
    "required": ["subject", "body"],
    "additionalProperties": False,
}


def _contact(conn: sqlite3.Connection, tenant_id: str, account_id: str) -> str | None:
    """An active contact on the account (or a duplicate folded into it), champion first."""
    row = conn.execute(
        "SELECT v.email FROM sf_contact_version v JOIN account_alias a ON a.tenant_id=v.tenant_id"
        " AND a.sfdc_id=v.sfdc_account JOIN (SELECT contact_id, MAX(last_modified) lm FROM sf_contact_version"
        " WHERE tenant_id=? GROUP BY contact_id) l ON l.contact_id=v.contact_id AND l.lm=v.last_modified"
        " WHERE v.tenant_id=? AND a.account_id=? AND v.inactive=0 AND v.email IS NOT NULL"
        " ORDER BY v.is_champion DESC, v.last_modified DESC LIMIT 1", (tenant_id, tenant_id, account_id)).fetchone()
    return row[0] if row else None


def _inputs(conn: sqlite3.Connection, tenant_id: str, account_id: str, as_of: str) -> dict:
    acct = conn.execute("SELECT name, owner_email FROM account WHERE tenant_id=? AND account_id=?",
                        (tenant_id, account_id)).fetchone()
    s = conn.execute("SELECT reasons, features, changes FROM score WHERE tenant_id=? AND account_id=? AND as_of=?",
                     (tenant_id, account_id, as_of)).fetchone()
    tickets = [json.loads(r[0]).get("subject") for r in conn.execute(
        "SELECT attrs FROM signal WHERE tenant_id=? AND account_id=? AND kind='ticket_created' AND available_at<=?"
        " AND occurred_at>? ORDER BY occurred_at DESC LIMIT 5",
        (tenant_id, account_id, as_of, timeutil.shift(as_of, days=-60)))]
    owner = acct["owner_email"] or ""
    changes = json.loads(s["changes"] or "null") or {}
    return {"account": acct["name"], "contact_email": _contact(conn, tenant_id, account_id),
            "csm_email": owner,
            "reasons": [r["text"] for r in json.loads(s["reasons"])],
            "changed_since_last_week": [d["text"] for d in changes.get("drivers", [])],
            "recent_ticket_subjects": [t for t in tickets if t],
            "renewal_date": json.loads(s["features"])["renewal_date"]}


def _template(i: dict) -> tuple[str, str]:
    lines = ["Hi,", "", f"I wanted to check in on how things are going at {i['account']}."]
    if i["recent_ticket_subjects"]:
        lines.append("I saw your team raised a few support requests recently, including "
                     f"\"{i['recent_ticket_subjects'][0]}\", and I'd like to make sure they were resolved properly.")
    if any("seats active" in r or "Active users" in r for r in i["reasons"]):
        lines.append("I'd also be happy to run a short session to help more of your team get value from the product.")
    lines += ["", "Would you have 20 minutes for a call this week?", "", "Best,", "[Your name]"]
    return f"Checking in — {i['account']}", "\n".join(lines)


def _llm(i: dict) -> tuple[str, str] | None:
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    client = anthropic.Anthropic(timeout=30.0, max_retries=2)
    try:
        response = client.beta.messages.create(
            model=settings.anthropic_model,
            max_tokens=2000,
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(i, indent=1)}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIError as e:  # any API failure falls back to the template; the run must not fail on drafting
        log.warning("draft LLM call failed: %s", e)
        return None
    if response.stop_reason != "end_turn":
        log.warning("draft LLM stopped with %s", response.stop_reason)
        return None
    out = json.loads(next(b.text for b in response.content if b.type == "text"))
    return out["subject"], out["body"]


def create_drafts(conn: sqlite3.Connection, tenant_id: str, run_id: int, as_of: str, account_ids: list[str]) -> dict:
    made = {"llm": 0, "template": 0, "already_pending": 0}
    for a in account_ids:
        if conn.execute("SELECT 1 FROM draft WHERE tenant_id=? AND account_id=? AND status='pending'",
                        (tenant_id, a)).fetchone():
            made["already_pending"] += 1
            continue
        i = _inputs(conn, tenant_id, a, as_of)
        written = _llm(i)
        generator = "llm" if written else "template"
        subject, body = written or _template(i)
        with tx(conn):
            conn.execute("INSERT INTO draft (tenant_id, account_id, as_of, run_id, to_email, subject, body, generator,"
                         " inputs, status) VALUES (?,?,?,?,?,?,?,?,?, 'pending')",
                         (tenant_id, a, as_of, run_id, i["contact_email"], subject, body, generator, json.dumps(i)))
        made[generator] += 1
    return made
