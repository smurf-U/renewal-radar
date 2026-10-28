"""Works out which customer account each incoming record belongs to, and turns it into a signal for that account.

The problem: every tool names the same customer differently. Salesforce uses its Account Id, the product uses a
workspace id, Stripe uses a customer id, and Zendesk and Gmail only have an email address. Salesforce is the one place
that lists all of these for each customer, like an address book. So every run:

1. loads any new Salesforce records (keeping every version, not just the latest),
2. rebuilds the address book from them: "workspace ws_123, Stripe cus_456, jane@acme.com all mean Acme". If the same
   company is in Salesforce twice, both records are folded into one account (the oldest),
3. looks up each new or waiting event in the address book and attaches it to its account.

If an event can't be matched yet, it waits ("parked") and is tried again on every later run. That's common: a Stripe
invoice can arrive months before anyone types the Stripe id into Salesforce. When it finally matches, the signal is
dated as known from the later of two moments: when the event arrived, and when the id that matched it arrived. Before
that, the system had no way of knowing whose event it was, so features for earlier dates must not count it.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from email.utils import parseaddr

from radar.db import tx
from radar.ingest.sources import sfdc_time, usage_fields

FREEMAIL = frozenset(("gmail.com", "googlemail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com",
                      "aol.com", "proton.me", "protonmail.com"))
BOUNCE_SENDERS = ("mailer-daemon@", "postmaster@")


def normalize_domain(value: str | None) -> str | None:
    if not value:
        return None
    d = re.sub(r"^[a-z]+://", "", value.strip().lower())
    d = d.split("/")[0].split(":")[0]
    d = d.removeprefix("www.")
    return d or None


def parse_money(value: object) -> float | None:
    """ARR arrives as a number, or as currency-formatted text from a legacy import ("$12,340.00")."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(re.sub(r"[^0-9.\-]", "", str(value)))
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------- salesforce
def load_salesforce(conn: sqlite3.Connection, tenant_id: str) -> int:
    rows = conn.execute("SELECT raw_id, arrived_at, body FROM raw_event WHERE tenant_id=? AND source='salesforce'"
                        " AND status='pending'", (tenant_id,)).fetchall()
    accounts, contacts, opps = [], [], []
    for r in rows:
        b = json.loads(r["body"])
        typ, modified = b["attributes"]["type"], sfdc_time(b["LastModifiedDate"])
        if typ == "Account":
            aliases = [d for d in (normalize_domain(x) for x in re.split(r"[,;\s]+", b.get("Alias_Domains__c") or ""))
                       if d]
            accounts.append((tenant_id, b["Id"], modified, r["arrived_at"], r["raw_id"], (b.get("Name") or "").strip(),
                             normalize_domain(b.get("Website")), json.dumps(aliases),
                             b.get("Stripe_Customer_Id__c"), b.get("Workspace_Id__c"),
                             (b.get("Owner_Email__c") or "").lower() or None, b.get("Segment__c"), b.get("Seats__c"),
                             parse_money(b.get("ARR__c")), b.get("Plan__c"), b.get("Status__c"),
                             b.get("Customer_Since__c"),
                             sfdc_time(b["CreatedDate"]) if b.get("CreatedDate") else None,
                             int(bool(b.get("Is_Test__c")))))
        elif typ == "Contact":
            contacts.append((tenant_id, b["Id"], modified, r["arrived_at"], r["raw_id"], b.get("AccountId"),
                             (b.get("Email") or "").strip().lower() or None, b.get("Title"),
                             int(bool(b.get("Is_Champion__c"))), int(bool(b.get("Inactive__c")))))
        else:
            opps.append((tenant_id, b["Id"], modified, r["arrived_at"], r["raw_id"], b.get("AccountId"),
                         b.get("StageName"), b.get("CloseDate"), parse_money(b.get("Amount")),
                         int(bool(b.get("IsClosed"))), int(bool(b.get("IsWon"))), b.get("Loss_Reason__c")))
    with tx(conn):
        conn.executemany("INSERT OR IGNORE INTO sf_account_version VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         accounts)
        conn.executemany("INSERT OR IGNORE INTO sf_contact_version VALUES (?,?,?,?,?,?,?,?,?,?)", contacts)
        conn.executemany("INSERT OR IGNORE INTO sf_opportunity_version VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", opps)
        conn.executemany("UPDATE raw_event SET status='resolved' WHERE raw_id=?", [(r["raw_id"],) for r in rows])
    return len(rows)


# --------------------------------------------------------------------------------------------------- identity
@dataclass
class Identity:
    tenant_domain: str
    alias: dict[str, str] = field(default_factory=dict)                     # sfdc id → canonical account id
    # (key type, key value) → (canonical account, when the key first arrived)
    keys: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    conflicts: int = 0

    def add(self, ktype: str, value: str | None, sfdc_id: str, first_seen: str) -> None:
        if not value or sfdc_id not in self.alias:
            return
        if ktype == "domain" and value == self.tenant_domain:
            return  # internal test accounts use the tenant's own domain; it must never identify a customer
        acct, k = self.alias[sfdc_id], (ktype, value)
        prev = self.keys.get(k)
        if prev is None or first_seen < prev[1]:
            if prev is not None and prev[0] != acct:
                self.conflicts += 1
            self.keys[k] = (acct, first_seen)
        elif prev[0] != acct:
            self.conflicts += 1

    def by_key(self, ktype: str, value: str | None) -> tuple[str, str] | None:
        return self.keys.get((ktype, value)) if value else None

    def by_email(self, address: str) -> tuple[tuple[str, str] | None, str]:
        """Returns ((account, first_seen) | None, how it matched or why it could not)."""
        address = address.strip().lower()
        if "@" not in address:
            return None, "no email address"
        hit = self.keys.get(("email", address))
        if hit:
            return hit, "contact_email"
        domain = address.rsplit("@", 1)[1]
        if domain == self.tenant_domain:
            return None, "internal address"
        if domain in FREEMAIL:
            return None, "personal email domain"
        hit = self.keys.get(("domain", domain))
        return (hit, "domain") if hit else (None, "unknown domain")


def rebuild_identity(conn: sqlite3.Connection, tenant_id: str) -> Identity:
    tenant_domain = conn.execute("SELECT email_domain FROM tenant WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
    latest = {r["sfdc_id"]: r for r in conn.execute(
        "SELECT v.* FROM sf_account_version v JOIN (SELECT sfdc_id, MAX(last_modified) lm FROM sf_account_version"
        " WHERE tenant_id=? GROUP BY sfdc_id) m ON v.sfdc_id=m.sfdc_id AND v.last_modified=m.lm WHERE v.tenant_id=?",
        (tenant_id, tenant_id))}

    def is_test(r: sqlite3.Row) -> bool:
        return bool(r["is_test"]) or r["domain"] == tenant_domain

    # Duplicate Salesforce accounts share a website. Fold each group onto the oldest record; on a tie, the record with
    # more identity keys filled in, then the lowest id, so the choice is stable across runs.
    groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
    ident = Identity(tenant_domain)
    for sid, r in latest.items():
        if r["domain"] and not is_test(r):
            groups[r["domain"]].append(r)
        else:
            ident.alias[sid] = sid
    for members in groups.values():
        members.sort(key=lambda r: (r["created_at"] or "9", -(bool(r["stripe_id"]) + bool(r["workspace_id"])),
                                    r["sfdc_id"]))
        for m in members:
            ident.alias[m["sfdc_id"]] = members[0]["sfdc_id"]

    for ktype, col in (("workspace_id", "workspace_id"), ("stripe_id", "stripe_id"), ("domain", "domain")):
        for r in conn.execute(f"SELECT sfdc_id, {col} v, MIN(arrived_at) fs FROM sf_account_version WHERE tenant_id=?"
                              f" AND {col} IS NOT NULL GROUP BY sfdc_id, {col}", (tenant_id,)):
            ident.add(ktype, r["v"], r["sfdc_id"], r["fs"])
    for r in conn.execute("SELECT sfdc_id, alias_domains, MIN(arrived_at) fs FROM sf_account_version WHERE tenant_id=?"
                          " GROUP BY sfdc_id, alias_domains", (tenant_id,)):
        for d in json.loads(r["alias_domains"] or "[]"):
            ident.add("domain", d, r["sfdc_id"], r["fs"])
    for r in conn.execute("SELECT sfdc_account, email, MIN(arrived_at) fs FROM sf_contact_version WHERE tenant_id=?"
                          " AND email IS NOT NULL GROUP BY sfdc_account, email", (tenant_id,)):
        ident.add("email", r["email"], r["sfdc_account"], r["fs"])

    merged: dict[str, list[str]] = defaultdict(list)
    for sid, acct in ident.alias.items():
        if sid != acct:
            merged[acct].append(sid)
    old_alias = dict(conn.execute("SELECT sfdc_id, account_id FROM account_alias WHERE tenant_id=?", (tenant_id,)))
    moved = [(new, tenant_id, old_alias[sid]) for sid, new in ident.alias.items()
             if sid in old_alias and old_alias[sid] != new and old_alias[sid] == sid]
    with tx(conn):
        conn.execute("DELETE FROM account_alias WHERE tenant_id=?", (tenant_id,))
        conn.executemany("INSERT INTO account_alias VALUES (?,?,?)",
                         [(tenant_id, s, a) for s, a in ident.alias.items()])
        # A record that used to be canonical was folded into another: move what was attributed to it.
        conn.executemany("UPDATE signal SET account_id=? WHERE tenant_id=? AND account_id=?", moved)
        conn.execute("DELETE FROM account WHERE tenant_id=?", (tenant_id,))
        conn.executemany(
            "INSERT INTO account VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(tenant_id, sid, r["name"], r["domain"], r["owner_email"], r["segment"], r["seats"], r["arr"], r["plan"],
              r["status"], r["customer_since"], int(is_test(r)), json.dumps(sorted(merged.get(sid, []))))
             for sid, r in latest.items() if ident.alias[sid] == sid])
    return ident


# ----------------------------------------------------------------------------------------------- event sources
@dataclass(frozen=True)
class Draft:
    kind: str
    num: float | None
    attrs: dict


def _gmail(b: dict, ident: Identity) -> tuple[Draft, tuple[tuple[str, str] | None, str]]:
    h = {x["name"].lower(): x["value"] for x in (b["payload"].get("headers") or [])}
    frm = parseaddr(h.get("from", ""))[1].lower()
    if frm.startswith(BOUNCE_SENDERS):
        kind, party = "email_bounce", h.get("x-failed-recipients", "")
    elif frm.endswith("@" + ident.tenant_domain):
        kind, party = "email_out", parseaddr(h.get("to", ""))[1]
    else:
        kind, party = "email_in", frm
    attrs = {"thread": b.get("threadId"), "subject": h.get("subject"), "snippet": (b.get("snippet") or "")[:300],
             "party": party.lower()}
    return Draft(kind, None, attrs), ident.by_email(party)


ZENDESK_KINDS = {"ticket.created": "ticket_created", "ticket.solved": "ticket_solved",
                 "ticket.satisfaction_rated": "ticket_csat"}


def _zendesk(b: dict, ident: Identity) -> tuple[Draft | None, tuple[tuple[str, str] | None, str]]:
    t = b["ticket"]
    requester = (t.get("requester") or {}).get("email") or ""
    kind = ZENDESK_KINDS.get(b["type"])
    if kind is None:
        return None, (None, f"unhandled event type {b['type']}")
    num = None
    if kind == "ticket_csat":
        num = 1.0 if ((t.get("satisfaction_rating") or {}).get("score") == "good") else 0.0
    attrs = {"ticket_id": t["id"], "priority": t.get("priority"), "tags": t.get("tags") or [],
             "subject": t.get("subject"), "requester": requester.lower()}
    return Draft(kind, num, attrs), ident.by_email(requester)


STRIPE_KINDS = {"invoice.paid": "invoice_paid", "invoice.payment_failed": "invoice_failed",
                "customer.subscription.deleted": "subscription_canceled"}


def _stripe(b: dict, ident: Identity) -> tuple[Draft | None, tuple[tuple[str, str] | None, str]]:
    obj = b["data"].get("object") or {}
    kind = STRIPE_KINDS.get(b["type"])
    if kind is None:
        return None, (None, f"unhandled event type {b['type']}")
    cents = obj.get("amount_paid") if kind == "invoice_paid" else obj.get("amount_due")
    attrs = {"invoice": obj.get("id"), "attempt": obj.get("attempt_count")}
    hit = ident.by_key("stripe_id", obj.get("customer"))
    how = "stripe_id" if hit else "unknown stripe customer"
    return Draft(kind, cents / 100 if cents is not None else None, attrs), (hit, how)


def _product(b: dict, ident: Identity) -> tuple[Draft, tuple[tuple[str, str] | None, str]]:
    u = usage_fields(b)
    attrs = {k: u[k] for k in ("period_start", "period_days", "core_actions", "generated_at")}
    hit = ident.by_key("workspace_id", u["workspace_id"])
    return Draft("usage", float(u["wau"]), attrs), (hit, "workspace_id" if hit else "unknown workspace")


HANDLERS = {"gmail": _gmail, "zendesk": _zendesk, "stripe": _stripe, "product": _product}
# Unknown keys may still arrive (park and retry). These reasons never will.
FINAL = ("personal email domain", "internal address", "no email address")


def resolve_events(conn: sqlite3.Connection, tenant_id: str, ident: Identity) -> dict:
    rows = conn.execute("SELECT raw_id, source, entity_key, occurred_at, arrived_at, body, attempts FROM raw_event"
                        " WHERE tenant_id=? AND source!='salesforce' AND status IN ('pending', 'parked')",
                        (tenant_id,)).fetchall()
    signals: list[tuple] = []
    updates: list[tuple[str, str | None, int]] = []
    stats: dict[str, int] = defaultdict(int)
    for r in rows:
        draft, (hit, how) = HANDLERS[r["source"]](json.loads(r["body"]), ident)
        if draft is None:
            updates.append(("unattributable", how, r["raw_id"]))
            stats["ignored"] += 1
        elif hit is None:
            final = how in FINAL
            updates.append(("unattributable" if final else "parked", how, r["raw_id"]))
            stats["unattributable" if final else "parked"] += 1
        else:
            account, key_seen = hit
            signals.append((tenant_id, account, draft.kind, r["occurred_at"], max(r["arrived_at"], key_seen),
                            r["entity_key"], draft.num, json.dumps(draft.attrs, separators=(",", ":")), how,
                            r["raw_id"]))
            updates.append(("resolved", None, r["raw_id"]))
            stats["resolved"] += 1
            if r["attempts"]:
                stats["resolved_after_parking"] += 1
    with tx(conn):
        conn.executemany("INSERT OR IGNORE INTO signal (tenant_id, account_id, kind, occurred_at, available_at,"
                         " entity_key, num, attrs, matched_by, raw_id) VALUES (?,?,?,?,?,?,?,?,?,?)", signals)
        conn.executemany("UPDATE raw_event SET status=?, note=?, attempts=attempts+1 WHERE raw_id=?", updates)
    stats["key_conflicts"] = ident.conflicts
    return dict(stats)
