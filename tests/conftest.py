from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import radar.ingest.load
import radar.pipeline
from radar.config import settings
from radar.db import connect, init_db


class Landing:
    """Hand-written landing files for one test: each test states exactly the records it is about."""

    def __init__(self, root: Path):
        self.root = root
        self.tenants: dict[str, str] = {}

    def tenant(self, tenant_id: str, email_domain: str) -> None:
        self.tenants[tenant_id] = email_domain
        (self.root / tenant_id).mkdir(parents=True, exist_ok=True)
        (self.root / "tenants.json").write_text(json.dumps({"tenants": [
            {"id": t, "name": t.title(), "email_domain": d} for t, d in self.tenants.items()]}))

    def add(self, tenant_id: str, source: str, arrived_at: str, body: dict) -> None:
        self.raw(tenant_id, source, json.dumps({"arrived_at": arrived_at, "body": body}))

    def raw(self, tenant_id: str, source: str, line: str) -> None:
        with open(self.root / tenant_id / f"{source}.jsonl", "a") as f:
            f.write(line + "\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    test_settings = dataclasses.replace(settings, data_dir=tmp_path, db_path=tmp_path / "radar.db")
    for module in (radar.ingest.load, radar.pipeline):
        monkeypatch.setattr(module, "settings", test_settings)
    conn = connect(test_settings.db_path)
    init_db(conn)
    yield conn, Landing(tmp_path / "landing")
    conn.close()


def sf_account(id: str, modified: str, website: str = "acme.com", **extra) -> dict:
    return {"attributes": {"type": "Account"}, "Id": id, "Name": "Acme Inc", "Website": website,
            "Owner_Email__c": "csm@vendor.io", "Segment__c": "MM", "Seats__c": 50, "ARR__c": 24000, "Plan__c": "annual",
            "Status__c": "Active", "Customer_Since__c": "2024-01-01", "CreatedDate": "2024-01-01T15:00:00.000+0000",
            "LastModifiedDate": modified, **extra}


def sf_contact(id: str, account: str, email: str, modified: str) -> dict:
    return {"attributes": {"type": "Contact"}, "Id": id, "AccountId": account, "Email": email, "Title": "COO",
            "Is_Champion__c": True, "Inactive__c": False, "LastModifiedDate": modified}


def zd_event(event_id: int, ticket_id: int, requester: str, created: str, etype: str = "ticket.created") -> dict:
    return {"id": event_id, "type": etype, "created_at": created,
            "ticket": {"id": ticket_id, "subject": "Sync stopped working", "priority": "high", "status": "new",
                       "requester": {"email": requester}, "tags": ["bug"]}}


def stripe_event(event_id: str, customer: str, created: int, etype: str = "invoice.paid") -> dict:
    return {"id": event_id, "object": "event", "type": etype, "created": created,
            "data": {"object": {"id": "in_1", "object": "invoice", "amount_paid": 200000, "customer": customer}}}
