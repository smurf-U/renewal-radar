from __future__ import annotations

import functools
import json

import pytest
from conftest import sf_account, zd_event
from fastapi.testclient import TestClient

import radar.web.app as web
from radar import model
from radar.db import connect
from radar.features import FEATURES
from radar.pipeline import register_tenants, run_tenant


def add_score(conn, tenant: str, account: str, owner: str, band: str = "red") -> None:
    conn.execute("INSERT INTO score VALUES (?,?,'2025-03-01T00:00:00Z',1,1,?,0.6,?,1,?,?,?,?,NULL)",
                 (tenant, account, owner, band, json.dumps([{"feature": "tickets_30d", "text": "1 support ticket"}]),
                  json.dumps({f: 0 for f in web.LABELS} | {"renewal_date": "2025-04-01", "days_to_renewal": 31}),
                  json.dumps({f: 0.0 for f in web.LABELS} | {"intercept": -3.0}), json.dumps({})))


@pytest.fixture
def two_orgs(env, monkeypatch, tmp_path):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.tenant("t2", "other.app")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001A", "2025-01-01T00:00:00.000+0000", Name="Alpha Co", **{"Owner_Email__c": "ann@vendor.io"}))
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001C", "2025-01-01T00:00:00.000+0000", website="gamma.com", Name="Gamma Co",
                        **{"Owner_Email__c": "cal@vendor.io"}))
    land.add("t2", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001B", "2025-01-01T00:00:00.000+0000", Name="Beta Co", **{"Owner_Email__c": "bo@other.app"}))
    land.add("t2", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-01T00:00:00Z"))
    register_tenants(conn)
    for t in ("t1", "t2"):
        conn.execute("UPDATE tenant SET clock='2025-03-01T00:00:00Z' WHERE tenant_id=?", (t,))
        assert run_tenant(conn, t, trigger="test")["status"] == "ok"
    add_score(conn, "t1", "001A", "ann@vendor.io")
    add_score(conn, "t1", "001C", "cal@vendor.io")
    add_score(conn, "t2", "001B", "bo@other.app")
    monkeypatch.setattr(web, "connect", functools.partial(connect, tmp_path / "radar.db"))
    client = TestClient(web.app)
    assert client.post("/login", data={"tenant": "t1", "csm": "ann@vendor.io"}).status_code == 200
    return conn, client


def test_signed_out_user_is_sent_to_login(env):
    assert TestClient(web.app).get("/", follow_redirects=False).headers["location"] == "/login"


def test_worklist_shows_only_the_signed_in_csms_accounts(two_orgs):
    _, client = two_orgs
    page = client.get("/").text
    assert "Alpha Co" in page and "Gamma Co" not in page and "Beta Co" not in page


def test_another_orgs_account_and_records_are_not_found(two_orgs):
    conn, client = two_orgs
    assert client.get("/accounts/001A").status_code == 200
    assert client.get("/accounts/001B").status_code == 404
    other = conn.execute("SELECT raw_id FROM raw_event WHERE tenant_id='t2' LIMIT 1").fetchone()[0]
    assert client.get(f"/events/{other}").status_code == 404


def test_login_cannot_pair_an_org_with_another_orgs_csm(two_orgs):
    _, client = two_orgs
    assert client.post("/login", data={"tenant": "t1", "csm": "bo@other.app"}).status_code == 400


def test_csm_cannot_decide_another_csms_draft(two_orgs):
    conn, client = two_orgs
    conn.execute("INSERT INTO draft (tenant_id, account_id, as_of, run_id, subject, body, generator, inputs, status)"
                 " VALUES ('t1','001C','2025-03-01T00:00:00Z',1,'s','b','template','{}','pending')")
    draft_id = conn.execute("SELECT draft_id FROM draft").fetchone()[0]
    assert client.post(f"/drafts/{draft_id}/approve", follow_redirects=False).status_code == 404
    assert conn.execute("SELECT status FROM draft").fetchone()[0] == "pending"


def test_each_csm_is_alerted_once_and_only_about_their_own_accounts(two_orgs):
    from radar.notify import notify_csms
    conn, client = two_orgs
    out = notify_csms(conn, "t1", 1, "2025-03-01T00:00:00Z", ["001A", "001C"])
    assert out["notified"] == 2
    alerts = {r["to_email"]: r for r in conn.execute("SELECT * FROM notification")}
    assert "Alpha Co" in alerts["ann@vendor.io"]["body"] and "Gamma Co" not in alerts["ann@vendor.io"]["body"]
    assert "Gamma Co" in alerts["cal@vendor.io"]["body"]
    assert alerts["ann@vendor.io"]["channel"] == "stored"  # no SMTP configured
    # The same date again (a retried run) alerts nobody twice.
    assert notify_csms(conn, "t1", 2, "2025-03-01T00:00:00Z", ["001A", "001C"])["already_notified"] == 2
    page = client.get("/notifications").text
    assert "Alpha Co" in page and "Gamma Co" not in page


def test_a_failed_send_is_recorded_and_does_not_fail_the_run(two_orgs, monkeypatch):
    import dataclasses

    import radar.notify as notify
    conn, _ = two_orgs
    monkeypatch.setattr(notify, "settings", dataclasses.replace(notify.settings, smtp_host="smtp.invalid"))

    def refuse(*_):
        raise OSError("connection refused")
    monkeypatch.setattr(notify, "_send", refuse)
    assert notify.notify_csms(conn, "t1", 1, "2025-03-01T00:00:00Z", ["001A"])["failed"] == 1
    row = conn.execute("SELECT channel, sent_at, error FROM notification").fetchone()
    assert (row["channel"], row["sent_at"]) == ("smtp", None) and "connection refused" in row["error"]


def test_dismissing_a_draft_needs_a_reason_and_stores_it(two_orgs):
    conn, client = two_orgs
    conn.execute("INSERT INTO draft (tenant_id, account_id, as_of, run_id, subject, body, generator, inputs, status)"
                 " VALUES ('t1','001A','2025-03-01T00:00:00Z',1,'s','b','template','{}','pending')")
    draft_id = conn.execute("SELECT draft_id FROM draft").fetchone()[0]
    assert client.post(f"/drafts/{draft_id}/dismiss", follow_redirects=False).status_code == 400
    assert conn.execute("SELECT status FROM draft").fetchone()[0] == "pending"
    assert client.post(f"/drafts/{draft_id}/dismiss", data={"reason": "not_at_risk"},
                       follow_redirects=False).status_code == 303
    assert tuple(conn.execute("SELECT status, dismiss_reason FROM draft").fetchone()) == ("dismissed", "not_at_risk")


def test_verify_recomputes_the_stored_score_and_flags_a_mismatch(env, monkeypatch, tmp_path):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001A", "2025-01-01T00:00:00.000+0000", **{"Owner_Email__c": "ann@vendor.io"}))
    land.add("t1", "zendesk", "2025-02-10T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-10T00:00:00Z"))
    register_tenants(conn)
    conn.execute("UPDATE tenant SET clock='2025-03-01T00:00:00Z'")
    n = len(FEATURES)
    model._save(conn, "t1", "2025-03-01T00:00:00Z",
                {"features": list(FEATURES), "mean": [0.0] * n, "std": [1.0] * n, "coef": [0.3] * n, "intercept": -3.0},
                {})
    assert run_tenant(conn, "t1", trigger="test")["status"] == "ok"
    monkeypatch.setattr(web, "connect", functools.partial(connect, tmp_path / "radar.db"))
    client = TestClient(web.app)
    client.post("/login", data={"tenant": "t1", "csm": "ann@vendor.io"})
    assert "verified" in client.get("/accounts/001A/verify").text
    conn.execute("UPDATE score SET p_churn = p_churn + 0.01")  # what the CSM was shown no longer matches the records
    page = client.get("/accounts/001A/verify").text
    assert "mismatch" in page and "verified" not in page
