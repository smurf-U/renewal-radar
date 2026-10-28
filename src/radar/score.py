"""Score every live account at the tenant's clock and store the result, with everything needed to explain it.

Scores are appended, never updated: one row per account per as-of time. A second run at the same clock does nothing,
so the agent can retry a run safely.

Each score also records what changed since the account's score a week earlier (the CSM's Monday-to-Monday view): how
the probability moved, and which features moved it most. Because a score is exactly the sum of its contributions, the
change in score is exactly the sum of the changes in contributions, so "what changed" is arithmetic on stored rows,
not a guess. When the model was retrained in between, last week's stored feature values are re-scored with the current
model, so the drivers compare like with like.
"""

from __future__ import annotations

import json
import math
import sqlite3

import pandas as pd

from radar import bands, features, model
from radar.db import tx
from radar.features import FEATURES, LABELS, fmt

SHOWN = (*FEATURES, "days_to_renewal", "emails_in_90d", "emails_out_90d")
LOOKBACK_DAYS = 7
MIN_DELTA = 0.05  # log-odds; smaller moves are noise, not a reason


def baseline_scores(conn: sqlite3.Connection, tenant_id: str, as_of: str) -> dict[str, sqlite3.Row]:
    """Per account, the score to compare against: the latest one at least a week old, else the oldest there is."""
    week_ago = pd.Timestamp(as_of) - pd.Timedelta(days=LOOKBACK_DAYS)
    cutoff = week_ago.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = conn.execute(
        "SELECT s.account_id, s.as_of, s.p_churn, s.band, s.model_id, s.features, s.contributions FROM score s JOIN"
        " (SELECT account_id, COALESCE(MAX(CASE WHEN as_of<=? THEN as_of END), MIN(as_of)) m FROM score"
        " WHERE tenant_id=? AND as_of<? GROUP BY account_id) b ON s.account_id=b.account_id AND s.as_of=b.m"
        " WHERE s.tenant_id=?", (cutoff, tenant_id, as_of, tenant_id))
    return {r["account_id"]: r for r in rows}


def what_changed(base: sqlite3.Row | None, p: float, model_id: int, feats: dict, contrib: dict,
                 params: dict | None = None) -> dict | None:
    if base is None:
        return None
    out = {"since": base["as_of"], "p_from": base["p_churn"], "p_to": p, "band_from": base["band"], "drivers": []}
    old_f, old_c = json.loads(base["features"]), json.loads(base["contributions"])
    if base["model_id"] != model_id:
        if params is None:
            out["note"] = "scored by a different model version, so the move is not attributed to signals"
            return out
        old_c = dict(zip(params["features"], (params["coef"][i] * (old_f[f] - params["mean"][i]) / params["std"][i]
                                              for i, f in enumerate(params["features"]))))
        out["note"] = "model retrained since; signals below are compared using the current model"
    up = p >= base["p_churn"]
    moves = sorted(((f, contrib[f] - old_c[f]) for f in FEATURES), key=lambda m: -m[1] if up else m[1])
    for f, delta in moves[:3]:
        if (delta >= MIN_DELTA) if up else (delta <= -MIN_DELTA):
            out["drivers"].append({"feature": f, "delta": round(delta, 3),
                                   "text": f"{LABELS[f]}: {fmt(f, old_f[f])} → {fmt(f, feats[f])}"})
    return out


def previous_bands(conn: sqlite3.Connection, tenant_id: str, as_of: str) -> dict[str, str]:
    return dict(conn.execute(
        "SELECT s.account_id, s.band FROM score s JOIN (SELECT account_id, MAX(as_of) m FROM score"
        " WHERE tenant_id=? AND as_of<? GROUP BY account_id) l ON s.account_id=l.account_id AND s.as_of=l.m"
        " WHERE s.tenant_id=?", (tenant_id, as_of, tenant_id)))


def score_tenant(conn: sqlite3.Connection, tenant_id: str, run_id: int, clock: str) -> dict:
    if conn.execute("SELECT 1 FROM score WHERE tenant_id=? AND as_of=? LIMIT 1", (tenant_id, clock)).fetchone():
        return {"skipped": "already scored at this clock", "newly_red": []}
    d = features.load(conn, tenant_id)
    trained, retrained = None, None
    if model.current(conn, tenant_id) is None:
        try:
            trained = model.train(conn, tenant_id, d, clock)
        except model.NotEnoughHistory as e:
            # A new customer org: data still loads and matches, but nothing is scored until there is history to learn
            # from. Showing a guessed score would break "everything shown was computed from this org's data".
            return {"skipped": str(e), "newly_red": []}
    elif model.retrain_due(conn, tenant_id, clock):
        try:
            retrained = model.retrain(conn, tenant_id, d, clock)
        except model.NotEnoughHistory as e:  # keep scoring with the current model
            retrained = {"skipped": str(e)}
    model_id, params = model.current(conn, tenant_id)

    f = features.compute(d, pd.Timestamp(clock), with_lineage=True)
    p, contrib = model.explain(params, f)
    f["p"] = p
    prev = previous_bands(conn, tenant_id, clock)
    base = baseline_scores(conn, tenant_id, clock)
    f["band"] = [bands.assign(float(x), bool(s)) for x, s in zip(f["p"], f["sufficient"])]
    # Within each CSM's book: scored accounts by risk, then the ones without enough data to score.
    order = f.assign(_insufficient=~f["sufficient"]).sort_values(["owner_email", "_insufficient", "p"],
                                                                  ascending=[True, True, False])
    f["rank"] = order.groupby("owner_email").cumcount().reindex(f.index) + 1

    rows = []
    for a, r in f.iterrows():
        c = contrib.loc[a]
        reasons = model.top_reasons(r, c) if r["band"] != bands.INSUFFICIENT else []
        feats = {k: (float(r[k]) if k != "days_to_renewal" else int(r[k])) for k in SHOWN}
        contribs = {k: round(float(v), 4) for k, v in c.items()}
        changed = what_changed(base.get(a), float(r["p"]), model_id, feats, contribs, params)
        rows.append((tenant_id, a, clock, run_id, model_id, r["owner_email"], float(r["p"]), r["band"], int(r["rank"]),
                     json.dumps(reasons),
                     json.dumps(feats | {"renewal_date": r["renewal_date"], "arr": r["arr"],
                                         "sufficient": bool(r["sufficient"])}),
                     json.dumps(contribs | {"intercept": params["intercept"]}),
                     json.dumps(r["lineage"]), json.dumps(changed)))
    with tx(conn):
        conn.executemany("INSERT OR IGNORE INTO score VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    newly_red = [a for a in f.index if f.at[a, "band"] == bands.RED and prev.get(a) != bands.RED]
    counts = f["band"].value_counts().to_dict()
    return {"scored": len(rows), "model_id": model_id, "trained_model": trained, "retrained": retrained,
            "bands": counts,
            "newly_red": newly_red}


def verify(conn: sqlite3.Connection, tenant_id: str, account_id: str) -> dict | None:
    """Recompute an account's latest stored score from scratch and compare: features from the stored source records
    as of the score's date, then the probability from the stored model version. Nothing is written."""
    s = conn.execute("SELECT * FROM score WHERE tenant_id=? AND account_id=? ORDER BY as_of DESC LIMIT 1",
                     (tenant_id, account_id)).fetchone()
    if s is None:
        return None
    params = json.loads(conn.execute("SELECT params FROM model_version WHERE tenant_id=? AND model_id=?",
                                     (tenant_id, s["model_id"])).fetchone()[0])
    f = features.compute(features.load(conn, tenant_id), pd.Timestamp(s["as_of"]))
    out = {"as_of": s["as_of"], "model_id": s["model_id"], "run_id": s["run_id"], "checks": []}
    if account_id not in f.index:
        out["error"] = "the account is not a live customer at that date in the stored records"
        return out
    stored, r = json.loads(s["features"]), f.loc[account_id]
    for k in SHOWN:
        now = int(r[k]) if k == "days_to_renewal" else float(r[k])
        out["checks"].append({"what": LABELS.get(k, k), "stored": fmt(k, stored[k]) if k in LABELS else stored[k],
                              "recomputed": fmt(k, now) if k in LABELS else now,
                              "ok": math.isclose(stored[k], now, rel_tol=1e-9, abs_tol=1e-9)})
    p, _ = model.explain(params, f.loc[[account_id]])
    out["checks"].append({"what": "Probability of churn", "stored": f"{s['p_churn']:.4%}", "recomputed": f"{p[0]:.4%}",
                          "ok": math.isclose(s["p_churn"], float(p[0]), abs_tol=1e-9)})
    # The reasons are the score: baseline plus stored contributions must give back the stored log-odds. Contributions
    # are stored to 4 decimals, hence the tolerance.
    contrib = json.loads(s["contributions"])
    total = contrib["intercept"] + sum(contrib[k] for k in params["features"])
    logit = math.log(s["p_churn"] / (1 - s["p_churn"]))
    out["checks"].append({"what": "Baseline + contributions = score (log-odds)", "stored": f"{total:+.3f}",
                          "recomputed": f"{logit:+.3f}", "ok": math.isclose(total, logit, abs_tol=1e-3)})
    out["ok"] = all(c["ok"] for c in out["checks"])
    return out
