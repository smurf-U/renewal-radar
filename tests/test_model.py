from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from conftest import sf_account, zd_event

from radar import features, model
from radar.drafts import create_drafts
from radar.pipeline import register_tenants, run_tenant
from radar.worker import next_clock

T = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def load_at(conn, clock: str, tenant_id: str = "t1") -> features.TenantData:
    register_tenants(conn)
    conn.execute("UPDATE tenant SET clock=? WHERE tenant_id=?", (clock, tenant_id))
    out = run_tenant(conn, tenant_id, trigger="test")
    assert out["status"] == "ok", out["error"]
    return features.load(conn, tenant_id)


def test_feature_only_counts_what_had_arrived_by_the_as_of_date(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    # Opened on 10 Feb, but the webhook only reached us on 5 Mar.
    land.add("t1", "zendesk", "2025-03-05T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-10T00:00:00Z"))
    d = load_at(conn, "2025-03-10T00:00:00Z")
    assert features.compute(d, T("2025-02-20")).at["001A", "tickets_30d"] == 0
    assert features.compute(d, T("2025-03-06")).at["001A", "tickets_30d"] == 1


def test_tickets_from_a_product_wide_incident_are_not_counted(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    land.add("t1", "zendesk", "2025-02-10T00:00:00Z", zd_event(1, 10, "ops@acme.com", "2025-02-10T00:00:00Z"))
    outage = zd_event(2, 11, "ops@acme.com", "2025-02-11T00:00:00Z")
    outage["ticket"]["tags"] = ["bug", "incident"]
    land.add("t1", "zendesk", "2025-02-11T00:00:00Z", outage)
    d = load_at(conn, "2025-03-01T00:00:00Z")
    assert features.compute(d, T("2025-03-01")).at["001A", "tickets_30d"] == 1


def test_account_with_no_recent_activity_is_insufficient_not_green(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2024-01-01T00:00:00Z", sf_account("001A", "2024-01-01T00:00:00.000+0000"))
    d = load_at(conn, "2025-03-01T00:00:00Z")
    assert not features.compute(d, T("2025-03-01")).at["001A", "sufficient"]


def test_new_customer_org_without_history_loads_data_but_is_not_scored(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    register_tenants(conn)
    out = run_tenant(conn, "t1", trigger="test")
    assert out["status"] == "ok"
    assert "not enough labelled history" in out["stats"]["score"]["result"]["skipped"]
    assert conn.execute("SELECT COUNT(*) FROM score").fetchone()[0] == 0


def test_reasons_add_up_to_the_score():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(500, len(features.FEATURES))), columns=list(features.FEATURES))
    rows["churned"] = (rows["usage_per_seat"] + rng.normal(size=500) < -1).astype(int)
    params = model.fit(rows)
    p, contrib = model.explain(params, rows)
    np.testing.assert_allclose(params["intercept"] + contrib.sum(axis=1), np.log(p / (1 - p)), rtol=1e-9)


def test_training_never_uses_a_snapshot_whose_outcome_is_still_unknown():
    clock = T("2026-10-05")
    dates = model.snapshot_dates(model.label_cutoff(clock))
    assert dates[-1] + model.HORIZON + pd.Timedelta(days=model.LABEL_LAG_DAYS) <= clock


def test_a_reason_is_shown_only_when_the_value_is_actually_a_risk():
    row = pd.Series({f: 0.0 for f in features.FEATURES} | {"is_monthly": 0, "tickets_30d": 2, "days_to_renewal": 200})
    contrib = pd.Series({f: 0.0 for f in features.FEATURES} | {"is_monthly": 0.9, "tickets_30d": 0.4})
    # Annual accounts are riskier than monthly ones in the model, but "Monthly plan" must not be the reason given.
    assert [r["text"] for r in model.top_reasons(row, contrib)] == ["2 support tickets in 30 days"]


def test_a_draft_is_not_repeated_while_one_is_pending(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    land.add("t1", "salesforce", "2025-01-01T00:00:00Z", sf_account("001A", "2025-01-01T00:00:00.000+0000"))
    load_at(conn, "2025-03-01T00:00:00Z")
    conn.execute("INSERT INTO score VALUES ('t1','001A','2025-03-01T00:00:00Z',1,1,'csm@vendor.io',0.6,'red',1,?,?,"
                 "'{}','{}',NULL)", (json.dumps([{"feature": "tickets_30d", "text": "2 support tickets in 30 days"}]),
                           json.dumps({"renewal_date": "2025-04-01"})))
    assert create_drafts(conn, "t1", 1, "2025-03-01T00:00:00Z", ["001A"])["template"] == 1
    assert create_drafts(conn, "t1", 2, "2025-03-01T00:00:00Z", ["001A"])["already_pending"] == 1
    draft = conn.execute("SELECT status, subject, inputs FROM draft").fetchone()
    assert draft["status"] == "pending" and "Acme" in draft["subject"]
    assert json.loads(draft["inputs"])["reasons"] == ["2 support tickets in 30 days"]


def test_worker_retries_a_failed_day_and_advances_after_a_good_one(env):
    conn, land = env
    land.tenant("t1", "vendor.io")
    register_tenants(conn)
    conn.execute("UPDATE tenant SET clock='2026-10-05T00:00:00Z'")
    assert next_clock(conn, "t1") == "2026-10-05T00:00:00Z"  # never ran
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO run (tenant_id, trigger, clock, started_at, status) VALUES "
                 "('t1','schedule','2026-10-05T00:00:00Z',?, 'failed')", (now,))
    assert next_clock(conn, "t1") == "2026-10-05T00:00:00Z"  # failed: same day again
    conn.execute("INSERT INTO run (tenant_id, trigger, clock, started_at, status) VALUES "
                 "('t1','schedule','2026-10-05T00:00:00Z',?, 'ok')", (now,))
    assert next_clock(conn, "t1") == "2026-10-06T00:00:00Z"


def test_what_changed_names_the_signals_that_moved_the_score():
    from radar.score import what_changed
    zero = {f: 0.0 for f in features.FEATURES}
    base = {"as_of": "2026-09-28T00:00:00Z", "p_churn": 0.12, "band": "yellow", "model_id": 1,
            "features": json.dumps(zero | {"usage_per_seat": 0.40, "champion_left_90d": 0}),
            "contributions": json.dumps(zero | {"usage_per_seat": 0.2, "champion_left_90d": -0.1})}
    now_f = zero | {"usage_per_seat": 0.13, "champion_left_90d": 1}
    now_c = zero | {"usage_per_seat": 1.0, "champion_left_90d": 0.6, "tickets_30d": 0.01}
    out = what_changed(base, 0.37, 1, now_f, now_c)
    assert (out["p_from"], out["p_to"]) == (0.12, 0.37)
    assert [d["text"] for d in out["drivers"]] == ["Share of seats active: 40% → 13%", "Champion left (90 days): no → yes"]
    # Retrained in between, model unknown: the move is reported but not attributed.
    assert what_changed(base, 0.37, 2, now_f, now_c)["drivers"] == []
    # With the current model, last week's stored values are re-scored by it, so the drivers compare like with like.
    n = len(features.FEATURES)
    params = {"features": list(features.FEATURES), "mean": [0.0] * n, "std": [1.0] * n, "intercept": 0.0,
              "coef": [-2.0 if f == "usage_per_seat" else 0.0 for f in features.FEATURES]}
    retrained = what_changed(base, 0.37, 2, now_f, now_c, params)
    assert [d["feature"] for d in retrained["drivers"]] == ["usage_per_seat", "champion_left_90d"]
    assert retrained["drivers"][0]["delta"] == 1.8 and "retrained" in retrained["note"]
    assert what_changed(None, 0.37, 1, now_f, now_c) is None


CLOCK = "2026-10-05T00:00:00Z"


def snapshot_rows(dates, reversed_before=None):
    """Labelled rows where low seat usage means churn, or the opposite before `reversed_before`."""
    rng = np.random.default_rng(1)
    frames = []
    for t in dates:
        f = pd.DataFrame(rng.normal(size=(200, len(features.FEATURES))), columns=list(features.FEATURES),
                         index=[f"a{i}" for i in range(200)])
        sign = -1 if reversed_before is not None and t < reversed_before else 1
        f["churned"] = (sign * f["usage_per_seat"] + rng.normal(scale=0.5, size=200) < -1.2).astype(int)
        f["as_of"], f["owner_email"] = t, ["c1@vendor.io", "c2@vendor.io"] * 100
        frames.append(f)
    return pd.concat(frames)


def test_weekly_retrain_replaces_a_model_that_ranks_worse(env, monkeypatch):
    conn, _ = env
    monkeypatch.setattr(model, "labelled_rows", lambda d, dates, known_at: snapshot_rows(dates))
    dates = model.snapshot_dates(model.label_cutoff(T(CLOCK)))
    backwards = model.fit(snapshot_rows(dates, reversed_before=T("2100-01-01")))
    stale = model._save(conn, "t1", "2026-09-28T00:00:00Z", backwards, {})
    assert model.retrain_due(conn, "t1", CLOCK)
    out = model.retrain(conn, "t1", None, CLOCK)
    assert out["promoted"] and out["candidate_p_at_k"] > out["current_p_at_k"]
    assert model.current(conn, "t1")[0] == out["model_id"] != stale
    assert not model.retrain_due(conn, "t1", CLOCK)


def test_weekly_retrain_that_ranks_worse_is_rejected_and_the_current_model_stays(env, monkeypatch):
    conn, _ = env
    dates = model.snapshot_dates(model.label_cutoff(T(CLOCK)))
    val_start = dates[-model.VALIDATION_SNAPSHOTS]
    # The data the candidate is fitted on says the opposite of what the latest outcomes show.
    monkeypatch.setattr(model, "labelled_rows",
                        lambda d, dates, known_at: snapshot_rows(dates, reversed_before=val_start))
    good = model._save(conn, "t1", "2026-09-28T00:00:00Z", model.fit(snapshot_rows(dates)), {})
    out = model.retrain(conn, "t1", None, CLOCK)
    assert not out["promoted"] and out["candidate_p_at_k"] < out["current_p_at_k"]
    assert model.current(conn, "t1")[0] == good
    status, gate = conn.execute("SELECT status, gate FROM model_version WHERE model_id=?",
                                (out["model_id"],)).fetchone()
    assert status == "rejected" and json.loads(gate)["passed"] is False
    assert not model.retrain_due(conn, "t1", CLOCK)  # a rejected attempt still waits a week before the next one
