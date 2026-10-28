"""Churn model: per-tenant logistic regression on point-in-time features.

Target: the account churns within `horizon_days` after the as-of date. Training rows are snapshots every 4 weeks over
history. A snapshot is only used once its outcome is knowable: its horizon must have ended, plus `LABEL_LAG_DAYS` for
renewals entered late in the CRM. Without that, recent snapshots would all look like "didn't churn" simply because the
future hasn't happened yet.

The fitted model is plain numbers (means, standard deviations, coefficients), stored as JSON. A feature's contribution
to an account's score is coefficient × standardised value; contributions plus the intercept are exactly the log-odds,
so the reasons shown to a CSM are the score, not an approximation of it.

Each tenant's model is retrained weekly behind a validation gate: a candidate is fitted without the most recent
labelled snapshots, and both it and the current model are scored on them. The candidate replaces the current model
only if it ranks churners into a CSM's top k at least as well. Otherwise it is kept as `rejected`, for the record,
and the current model stays. The current model has usually seen some of those snapshots in its own training, so the
comparison leans towards keeping it: a retrain has to be at least as good to replace a model that works.
"""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from radar import timeutil
from radar.config import settings
from radar.features import FEATURES, TenantData, churn_dates, compute

LABEL_LAG_DAYS = 30
SNAPSHOT_EVERY_DAYS = 28
MIN_HISTORY_DAYS = 180  # first snapshot needs some history behind it for trends
HORIZON = pd.Timedelta(days=settings.horizon_days)
RETRAIN_EVERY_DAYS = 7
VALIDATION_SNAPSHOTS = 3
GATE_TOLERANCE = 0.02  # top-k precision the candidate may trail by: one churner in 500 ranked slots is noise


class NotEnoughHistory(RuntimeError):
    """A tenant without labelled churn history yet (a new customer org) cannot have a fitted model."""


def label_cutoff(clock: pd.Timestamp) -> pd.Timestamp:
    """Latest as-of date whose outcome is fully known at `clock`."""
    return clock - HORIZON - pd.Timedelta(days=LABEL_LAG_DAYS)


def snapshot_dates(last: pd.Timestamp) -> list[pd.Timestamp]:
    """Every 4 weeks, counting back from `last`, after enough history has built up."""
    first = pd.Timestamp(settings.sim_start, tz="UTC") + pd.Timedelta(days=MIN_HISTORY_DAYS)
    dates, t = [], last.normalize()
    while t >= first:
        dates.append(t)
        t -= pd.Timedelta(days=SNAPSHOT_EVERY_DAYS)
    return dates[::-1]


def labelled_rows(d: TenantData, dates: list[pd.Timestamp], known_at: pd.Timestamp) -> pd.DataFrame:
    """Feature rows for each date, with `churned` = churned within the horizon after that date (as known at
    `known_at`)."""
    churned_on = churn_dates(d, known_at)
    frames = []
    for t in dates:
        f = compute(d, t)
        cd = churned_on.reindex(f.index)
        f["churned"] = ((cd > t) & (cd <= t + HORIZON)).astype(int)
        f["as_of"] = t
        frames.append(f)
    return pd.concat(frames) if frames else pd.DataFrame()


def fit(rows: pd.DataFrame) -> dict:
    X = rows[list(FEATURES)].to_numpy(float)
    y = rows["churned"].to_numpy(int)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0  # a feature that never varies contributes nothing
    lr = LogisticRegression(C=1.0, max_iter=2000)  # L2 by default: shrinks weights when churners are few
    lr.fit((X - mean) / std, y)
    return {"features": list(FEATURES), "mean": mean.tolist(), "std": std.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def explain(params: dict, rows: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Probability and per-feature contributions (log-odds) for each row."""
    X = rows[params["features"]].to_numpy(float)
    contrib = (X - np.array(params["mean"])) / np.array(params["std"]) * np.array(params["coef"])
    logit = params["intercept"] + contrib.sum(axis=1)
    return 1 / (1 + np.exp(-logit)), pd.DataFrame(contrib, index=rows.index, columns=params["features"])


def precision_at_k(df: pd.DataFrame, score_col: str, k: int, ascending: bool = False) -> float:
    """Mean over (snapshot, CSM) of the churn rate among that CSM's top-k accounts."""
    vals = []
    for _, g in df.groupby(["as_of", "owner_email"]):
        top = g.sort_values([score_col, "account_id"], ascending=[ascending, True]).head(k)
        vals.append(top["churned"].mean())
    return float(np.mean(vals))


def _labelled(d: TenantData, tenant_id: str, clock: str, dates: list[pd.Timestamp]) -> pd.DataFrame:
    rows = labelled_rows(d, dates, known_at=pd.Timestamp(timeutil.parse_iso(clock)))
    if rows.empty or rows["churned"].nunique() < 2:
        raise NotEnoughHistory(f"{tenant_id}: not enough labelled history to train at {clock}")
    return rows


def _training_info(dates: list[pd.Timestamp], rows: pd.DataFrame) -> dict:
    return {"from": dates[0].strftime("%Y-%m-%d"), "to": dates[-1].strftime("%Y-%m-%d"), "snapshots": len(dates),
            "rows": int(len(rows)), "churned": int(rows["churned"].sum()),
            "churn_rate": round(float(rows["churned"].mean()), 4)}


def _save(conn: sqlite3.Connection, tenant_id: str, clock: str, params: dict, training: dict, status: str = "active",
          gate: dict | None = None) -> int:
    return conn.execute("INSERT INTO model_version (tenant_id, trained_at, clock, params, training, status, gate)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (tenant_id, timeutil.now(), clock, json.dumps(params), json.dumps(training), status,
                         json.dumps(gate) if gate else None)).lastrowid


def train(conn: sqlite3.Connection, tenant_id: str, d: TenantData, clock: str) -> int:
    dates = snapshot_dates(label_cutoff(pd.Timestamp(timeutil.parse_iso(clock))))
    rows = _labelled(d, tenant_id, clock, dates)
    return _save(conn, tenant_id, clock, fit(rows), _training_info(dates, rows))


def retrain_due(conn: sqlite3.Connection, tenant_id: str, clock: str) -> bool:
    """A week since the last training attempt, promoted or not, so a rejected candidate is not retried daily."""
    last = conn.execute("SELECT MAX(clock) FROM model_version WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
    return last is None or timeutil.parse_iso(clock) - timeutil.parse_iso(last) >= pd.Timedelta(
        days=RETRAIN_EVERY_DAYS)


def retrain(conn: sqlite3.Connection, tenant_id: str, d: TenantData, clock: str) -> dict:
    """Fit a candidate on the latest labelled history and promote it only if it passes the validation gate."""
    current_id, current_params = current(conn, tenant_id)  # type: ignore[misc]
    dates = snapshot_dates(label_cutoff(pd.Timestamp(timeutil.parse_iso(clock))))
    rows = _labelled(d, tenant_id, clock, dates)
    val_dates = dates[-VALIDATION_SNAPSHOTS:]
    # As in evaluation: a fitting row's outcome window must close before validation starts, or the answer leaks in.
    fit_rows = rows[rows["as_of"] + HORIZON < val_dates[0]]
    if fit_rows["churned"].nunique() < 2:
        raise NotEnoughHistory(f"{tenant_id}: not enough labelled history before validation at {clock}")
    candidate = fit(fit_rows)
    val = rows[rows["as_of"].isin(val_dates)].reset_index(names="account_id")
    val["p_current"], _ = explain(current_params, val)
    val["p_candidate"], _ = explain(candidate, val)
    k = settings.csm_capacity
    gate = {"compared_with": current_id, "validated_on": [f"{t:%Y-%m-%d}" for t in val_dates],
            "rows": int(len(val)), "churned": int(val["churned"].sum()), "k": k,
            "current_p_at_k": round(precision_at_k(val, "p_current", k), 4),
            "candidate_p_at_k": round(precision_at_k(val, "p_candidate", k), 4), "tolerance": GATE_TOLERANCE}
    gate["passed"] = gate["candidate_p_at_k"] >= gate["current_p_at_k"] - GATE_TOLERANCE
    if gate["passed"]:  # validated; now refit on everything, so the newest labels are not left out of the live model
        model_id = _save(conn, tenant_id, clock, fit(rows), _training_info(dates, rows), "active", gate)
    else:
        model_id = _save(conn, tenant_id, clock, candidate, _training_info(dates, fit_rows), "rejected", gate)
    return {"model_id": model_id, "promoted": gate["passed"], "current_p_at_k": gate["current_p_at_k"],
            "candidate_p_at_k": gate["candidate_p_at_k"]}


def current(conn: sqlite3.Connection, tenant_id: str) -> tuple[int, dict] | None:
    row = conn.execute("SELECT model_id, params FROM model_version WHERE tenant_id=? AND status='active'"
                       " ORDER BY model_id DESC LIMIT 1", (tenant_id,)).fetchone()
    return (row["model_id"], json.loads(row["params"])) if row else None


def _n(r: pd.Series, feature: str, noun: str) -> str:
    n = int(r[feature])
    return f"{n} {noun}{'' if n == 1 else 's'}"


# How each feature reads to a CSM, and when it is a reason at all. A positive contribution only means "riskier than
# the average account"; it becomes a reason only when the value itself is something a CSM should act on. Without the
# check, an annual account would be told "Monthly plan" because monthly accounts happen to churn less.
REASONS = {
    "usage_change": (lambda r: r["usage_change"] <= -0.1,
                     lambda r: f"Active users {r['usage_change']:+.0%} vs previous 3 months"),
    "usage_per_seat": (lambda r: r["has_usage"] == 1 and r["usage_per_seat"] < 0.5,
                       lambda r: f"Only {r['usage_per_seat']:.0%} of seats active"),
    "has_usage": (lambda r: r["has_usage"] == 0, lambda r: "No recent product usage reported"),
    "tickets_30d": (lambda r: r["tickets_30d"] >= 1, lambda r: _n(r, "tickets_30d", "support ticket") + " in 30 days"),
    "urgent_tickets_30d": (lambda r: r["urgent_tickets_30d"] >= 1,
                           lambda r: _n(r, "urgent_tickets_30d", "urgent ticket") + " in 30 days"),
    "bad_csat_90d": (lambda r: r["bad_csat_90d"] >= 1,
                     lambda r: _n(r, "bad_csat_90d", "bad satisfaction rating") + " in 90 days"),
    "invoice_failed_90d": (lambda r: r["invoice_failed_90d"] >= 1,
                           lambda r: _n(r, "invoice_failed_90d", "failed payment") + " in 90 days"),
    "email_bounces_60d": (lambda r: r["email_bounces_60d"] >= 1,
                          lambda r: _n(r, "email_bounces_60d", "email") + " to the customer bounced in 60 days"),
    "reply_ratio_90d": (lambda r: r["reply_ratio_90d"] < 0.8,
                        lambda r: f"Customer replied to {r['reply_ratio_90d']:.0%} of emails in 90 days"),
    "champion_left_90d": (lambda r: r["champion_left_90d"] == 1, lambda r: "Champion marked inactive in Salesforce"),
    "renews_in_90d": (lambda r: r["renews_in_90d"] == 1,
                      lambda r: "Renewal due " + ("today" if int(r["days_to_renewal"]) == 0
                                                  else "in " + _n(r, "days_to_renewal", "day"))),
    "is_monthly": (lambda r: r["is_monthly"] == 1, lambda r: "Monthly plan: can cancel any month"),
}


def top_reasons(row: pd.Series, contrib: pd.Series, k: int = 3) -> list[dict]:
    """Up to k features that push this account's risk up and describe something actually wrong, with their exact
    contribution to the score."""
    out = []
    for f, v in contrib[contrib > 0].sort_values(ascending=False).items():
        applies, text = REASONS[f]
        if applies(row):
            out.append({"feature": f, "text": text(row), "contribution": round(float(v), 3)})
        if len(out) == k:
            break
    return out
