"""Source-specific parsing.

At ingest time each landed record only needs three things: a natural key to dedupe on, the entity it describes, and
when it happened. Anything that cannot provide those is quarantined with a reason. Attributing a record to an account
happens later (resolve.py), because the identity key that makes that possible may not have arrived yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from radar.timeutil import UTC, from_epoch, iso

SOURCES = ("salesforce", "zendesk", "gmail", "product", "stripe")


class Malformed(ValueError):
    pass


@dataclass(frozen=True)
class Parsed:
    source_key: str
    entity_key: str | None
    occurred_at: str


def sfdc_time(s: str) -> str:
    return iso(datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f%z"))


def _need(body: dict, *keys: str) -> None:
    missing = [k for k in keys if body.get(k) in (None, "")]
    if missing:
        raise Malformed(f"missing {', '.join(missing)}")


def parse_salesforce(b: dict) -> Parsed:
    typ = (b.get("attributes") or {}).get("type")
    if typ not in ("Account", "Contact", "Opportunity"):
        raise Malformed(f"unknown sobject type {typ!r}")
    _need(b, "Id", "LastModifiedDate")
    modified = sfdc_time(b["LastModifiedDate"])
    return Parsed(f"{typ}:{b['Id']}:{modified}", f"{typ}:{b['Id']}", modified)


def parse_zendesk(b: dict) -> Parsed:
    _need(b, "id", "type", "created_at", "ticket")
    if not (b["ticket"] or {}).get("id"):
        raise Malformed("missing ticket.id")
    occurred = iso(datetime.strptime(b["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC))
    return Parsed(str(b["id"]), f"ticket:{b['ticket']['id']}", occurred)


def parse_gmail(b: dict) -> Parsed:
    _need(b, "id", "internalDate", "payload")
    # internalDate is the mail server's receipt time. The Date header is the sender's clock and can drift by hours.
    return Parsed(b["id"], f"thread:{b.get('threadId')}", from_epoch(int(b["internalDate"]) / 1000))


def parse_stripe(b: dict) -> Parsed:
    _need(b, "id", "type", "created", "data")
    return Parsed(b["id"], (b["data"].get("object") or {}).get("id"), from_epoch(int(b["created"])))


def usage_fields(b: dict) -> dict:
    """A product-usage rollup in our internal shape."""
    if not b.get("workspace_id") or not b.get("week_start") or "wau" not in b:
        raise Malformed("usage rollup missing workspace_id, week_start or wau")
    return {"workspace_id": b["workspace_id"], "period_start": date.fromisoformat(b["week_start"]).isoformat(),
            "period_days": int(b.get("period_days", 7)), "wau": b["wau"], "core_actions": b.get("events"),
            "generated_at": iso(datetime.fromisoformat(b["generated_at"]))}


def parse_product(b: dict) -> Parsed:
    u = usage_fields(b)
    end = date.fromordinal(date.fromisoformat(u["period_start"]).toordinal() + u["period_days"])
    entity = f"{u['workspace_id']}:{u['period_start']}"
    # A restated rollup has the same entity but a later generated_at; both are kept and the later one wins downstream.
    return Parsed(f"{entity}:{u['generated_at']}", entity, f"{end.isoformat()}T00:00:00Z")


PARSERS = {
    "salesforce": parse_salesforce,
    "zendesk": parse_zendesk,
    "gmail": parse_gmail,
    "product": parse_product,
    "stripe": parse_stripe,
}
