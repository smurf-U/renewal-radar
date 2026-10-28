from __future__ import annotations

from datetime import datetime, timezone

from conftest import sf_account, sf_contact, stripe_event, zd_event

from radar.pipeline import register_tenants, run_tenant


def set_clock(conn, tenant_id: str, clock: str) -> None:
    conn.execute("UPDATE tenant SET clock=? WHERE tenant_id=?", (clock, tenant_id))


def run(conn, tenant_id: str = "t1", clock: str = "2026-01-01T00:00:00Z") -> dict:
    register_tenants(conn)
    set_clock(conn, tenant_id, clock)
    out = run_tenant(conn, tenant_id, trigger="test")
    assert out["status"] == "ok", out["error"]
    return out["stats"]


def count(conn, sql: str, *args) -> int:
    return conn.execute(sql, args).fetchone()[0]


def test_rerun_at_same_clock_changes_nothing(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-01T00:00:00Z"))
    run(conn)
    before = (count(conn, "SELECT COUNT(*) FROM raw_event"), count(conn, "SELECT COUNT(*) FROM signal"))
    stats = run(conn)
    assert stats["ingest"]["result"]["zendesk"]["read"] == 0
    assert (count(conn, "SELECT COUNT(*) FROM raw_event"), count(conn, "SELECT COUNT(*) FROM signal")) == before


def test_redelivered_event_is_stored_once(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    ev = zd_event(1, 10, "ops@acme.com", "2025-02-01T00:00:00Z")
    land.add("t1", "zendesk", "2025-02-01T00:00:00Z", ev)
    land.add("t1", "zendesk", "2025-02-02T09:00:00Z", ev)  # webhook retried a day later
    stats = run(conn)
    assert stats["ingest"]["result"]["zendesk"] == {"read": 2, "inserted": 1, "duplicates": 1, "quarantined": 0}
    assert count(conn, "SELECT COUNT(*) FROM signal WHERE kind='ticket_created'") == 1


def test_truncated_line_is_quarantined_and_does_not_block_later_lines(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    land.raw("t1", "zendesk", '{"arrived_at":"2025-02-01T00:00:00Z","body":{"id":1,"ty')
    land.add("t1", "zendesk", "2025-02-03T00:00:00Z", zd_event(2, 11, "ops@acme.com", "2025-02-03T00:00:00Z"))
    run(conn)
    assert count(conn, "SELECT COUNT(*) FROM quarantine WHERE source='zendesk'") == 1
    assert count(conn, "SELECT COUNT(*) FROM signal") == 1


def test_only_records_that_arrived_before_the_clock_are_ingested(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-03-01T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-27T00:00:00Z"))
    run(conn, clock="2025-02-28T00:00:00Z")
    assert count(conn, "SELECT COUNT(*) FROM raw_event WHERE source='zendesk'") == 0  # happened, not yet arrived
    run(conn, clock="2025-03-02T00:00:00Z")
    assert count(conn, "SELECT COUNT(*) FROM raw_event WHERE source='zendesk'") == 1


def test_event_with_unknown_key_is_parked_then_attributed_when_the_key_arrives(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    jan = int(datetime(2025, 1, 15, tzinfo=timezone.utc).timestamp())
    land.add("t1", "stripe", "2025-01-15T00:00:05Z", stripe_event("evt_1", "cus_X", jan))
    # Months later someone fills in the Stripe id on the Salesforce account.
    land.add("t1", "salesforce", "2025-04-01T00:00:00Z",
             sf_account("001A", "2025-04-01T00:00:00.000+0000", Stripe_Customer_Id__c="cus_X"))

    run(conn, clock="2025-02-01T00:00:00Z")
    assert conn.execute("SELECT status, note FROM raw_event WHERE source='stripe'").fetchone()[:] == \
        ("parked", "unknown stripe customer")

    run(conn, clock="2025-05-01T00:00:00Z")
    sig = conn.execute("SELECT account_id, occurred_at, available_at FROM signal WHERE kind='invoice_paid'").fetchone()
    # It happened in January, but the system could not have known it was Acme's until the key arrived in April.
    assert sig[:] == ("001A", "2025-01-15T00:00:00Z", "2025-04-01T00:00:00Z")


def test_duplicate_salesforce_accounts_fold_into_one(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001OLD", "2025-01-01T00:00:00.000+0000", website="https://www.acme.com/"))
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001DUP", "2025-01-01T00:00:01.000+0000", website="acme.com", Name="Acme, Inc. ",
                        CreatedDate="2024-06-01T15:00:00.000+0000"))
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_contact("003C", "001DUP", "Jo@Acme.com", "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "jo@acme.com", "2025-02-01T00:00:00Z"))
    run(conn)
    assert [r[0] for r in conn.execute("SELECT account_id FROM account")] == ["001OLD"]
    assert conn.execute("SELECT account_id, matched_by FROM signal").fetchone()[:] == ("001OLD", "contact_email")


def test_personal_email_is_never_attributed_by_domain(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "someone42@gmail.com", "2025-02-01T00:00:00Z"))
    run(conn)
    assert conn.execute("SELECT status, note FROM raw_event WHERE source='zendesk'").fetchone()[:] == \
        ("unattributable", "personal email domain")


def test_tenants_with_the_same_customer_domain_stay_separate(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.tenant("t2", "other.app")
    for t, acct in (("t1", "001T1"), ("t2", "001T2")):  # the same company is a customer of both tenants
        land.add(t, "salesforce", "2025-01-01T00:00:00Z", sf_account(acct, "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-01T00:00:00Z"))
    land.add("t2", "zendesk", "2025-02-01T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-01T00:00:00Z"))
    run(conn, "t1")
    run(conn, "t2")
    rows = conn.execute("SELECT tenant_id, account_id FROM signal ORDER BY tenant_id").fetchall()
    assert [r[:] for r in rows] == [("t1", "001T1"), ("t2", "001T2")]
    # Same Zendesk event id in both tenants is not a duplicate across tenants.
    assert count(conn, "SELECT COUNT(*) FROM raw_event WHERE source='zendesk'") == 2


def test_product_usage_restatements_are_kept_and_incomplete_rollups_quarantined(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z",
             sf_account("001A", "2025-01-01T00:00:00.000+0000", Workspace_Id__c="ws_1"))
    land.add("t1", "product", "2025-02-02T00:00:00Z",
             {"workspace_id": "ws_1", "week_start": "2025-01-06", "period_days": 28, "wau": 40, "events": 900,
              "generated_at": "2025-02-03T02:00:00+00:00"})
    rollup = {"workspace_id": "ws_1", "week_start": "2025-08-04", "period_days": 28, "wau": 30, "events": 700,
              "generated_at": "2025-09-01T02:00:00+00:00"}
    land.add("t1", "product", "2025-09-01T10:00:00Z", rollup)
    land.add("t1", "product", "2025-09-04T10:00:00Z",
             {**rollup, "wau": 33, "generated_at": "2025-09-04T02:00:00+00:00"})
    land.add("t1", "product", "2025-09-05T00:00:00Z", {"workspace_id": "ws_1", "week_start": "2025-08-04"})
    run(conn, clock="2025-10-01T00:00:00Z")
    rows = conn.execute("SELECT entity_key, num FROM signal WHERE kind='usage' ORDER BY available_at").fetchall()
    assert [r[:] for r in rows] == [("ws_1:2025-01-06", 40.0), ("ws_1:2025-08-04", 30.0), ("ws_1:2025-08-04", 33.0)]
    reason = conn.execute("SELECT reason FROM quarantine").fetchone()[0]
    assert reason == "usage rollup missing workspace_id, week_start or wau"
