"""Point-in-time features: what the system could have known about each account at a given moment.

Every feature for as-of time `t` uses only signals with `available_at <= t` and Salesforce versions with
`arrived_at <= t`. The same code builds training rows for past dates and the live score for today, so the model is
trained under exactly the data delays it will face in production.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import pandas as pd

# Model inputs, in a fixed order. `days_to_renewal` is shown to CSMs but not used by the model: an annual account can
# only churn at renewal, so what matters is whether renewal falls inside the 90-day horizon (`renews_in_90d`), not a
# straight-line count of days.
FEATURES = (
    "usage_change", "usage_per_seat", "has_usage",
    "tickets_30d", "urgent_tickets_30d", "bad_csat_90d",
    "invoice_failed_90d", "email_bounces_60d", "reply_ratio_90d",
    "champion_left_90d", "renews_in_90d", "is_monthly",
)
DAY = pd.Timedelta(days=1)
SIGNAL_KINDS = ("usage", "ticket_created", "ticket_csat", "invoice_failed", "subscription_canceled", "email_in",
                "email_out", "email_bounce")


@dataclass
class TenantData:
    signals: pd.DataFrame
    accounts: pd.DataFrame   # Salesforce account versions, with canonical account_id
    contacts: pd.DataFrame
    opps: pd.DataFrame
    test_ids: frozenset[str]


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


def load(conn: sqlite3.Connection, tenant_id: str) -> TenantData:
    alias = dict(conn.execute("SELECT sfdc_id, account_id FROM account_alias WHERE tenant_id=?", (tenant_id,)))
    sig = pd.read_sql_query(
        f"SELECT signal_id, account_id, kind, occurred_at, available_at, entity_key, num, attrs FROM signal"
        f" WHERE tenant_id=? AND kind IN ({','.join('?' * len(SIGNAL_KINDS))})", conn,
        params=(tenant_id, *SIGNAL_KINDS))
    attrs = sig["attrs"].map(json.loads)
    sig["incident"] = attrs.map(lambda a: "incident" in (a.get("tags") or []))
    sig["urgent"] = attrs.map(lambda a: a.get("priority") in ("urgent", "high")
                              or "escalation" in (a.get("tags") or []))
    sig["period_start"] = _ts(attrs.map(lambda a: a.get("period_start")))
    sig["generated_at"] = _ts(attrs.map(lambda a: a.get("generated_at")))
    sig["occurred_at"], sig["available_at"] = _ts(sig["occurred_at"]), _ts(sig["available_at"])
    sig = sig.drop(columns="attrs")

    acc = pd.read_sql_query("SELECT * FROM sf_account_version WHERE tenant_id=?", conn, params=(tenant_id,))
    con = pd.read_sql_query("SELECT * FROM sf_contact_version WHERE tenant_id=?", conn, params=(tenant_id,))
    opp = pd.read_sql_query("SELECT * FROM sf_opportunity_version WHERE tenant_id=?", conn, params=(tenant_id,))
    acc["account_id"] = acc["sfdc_id"].map(alias)
    con["account_id"] = con["sfdc_account"].map(alias)
    opp["account_id"] = opp["sfdc_account"].map(alias)
    for df, cols in ((acc, ("last_modified", "arrived_at")), (con, ("last_modified", "arrived_at")),
                     (opp, ("last_modified", "arrived_at"))):
        for c in cols:
            df[c] = _ts(df[c])
    acc["customer_since"] = _ts(acc["customer_since"])
    opp["close_date"] = _ts(opp["close_date"])
    test_ids = frozenset(r[0] for r in conn.execute("SELECT account_id FROM account WHERE tenant_id=? AND is_test=1",
                                                    (tenant_id,)))
    return TenantData(sig, acc.dropna(subset=["account_id"]), con.dropna(subset=["account_id"]),
                      opp.dropna(subset=["account_id"]), test_ids)


def churn_dates(d: TenantData, known_at: pd.Timestamp) -> pd.Series:
    """First churn date per account, from what had arrived by `known_at`: a lost renewal, a cancelled subscription,
    or the account marked Churned in Salesforce, whichever is earliest."""
    lost = d.opps[(d.opps["arrived_at"] <= known_at) & (d.opps["stage"] == "Closed Lost")]
    cancelled = d.signals[(d.signals["kind"] == "subscription_canceled") & (d.signals["available_at"] <= known_at)]
    marked = d.accounts[(d.accounts["arrived_at"] <= known_at) & (d.accounts["status"] == "Churned")]
    parts = [lost.groupby("account_id")["close_date"].min(), cancelled.groupby("account_id")["occurred_at"].min(),
             marked.groupby("account_id")["last_modified"].min()]
    return pd.concat(parts, axis=1).min(axis=1)


def live_accounts(d: TenantData, t: pd.Timestamp) -> pd.DataFrame:
    """Accounts that are customers at `t`, as far as the system knew at `t`, with their latest Salesforce fields."""
    v = d.accounts[d.accounts["arrived_at"] <= t].sort_values("last_modified")
    v = v.drop_duplicates("sfdc_id", keep="last")
    v = v[(v["sfdc_id"] == v["account_id"]) & ~v["account_id"].isin(d.test_ids)]
    v = v[(v["customer_since"] <= t) & (v["status"] != "Churned")]
    churned = churn_dates(d, t)
    v = v[~v["account_id"].isin(churned[churned <= t].index)]
    return v.set_index("account_id")[["name", "owner_email", "segment", "seats", "arr", "plan", "customer_since"]]


def _next_renewal(since: pd.Timestamp, t: pd.Timestamp, monthly: bool) -> pd.Timestamp:
    step = pd.DateOffset(months=1) if monthly else pd.DateOffset(years=1)
    n = (t.year - since.year) * (12 if monthly else 1) + ((t.month - since.month) if monthly else 0) - 1
    d = since + step * max(n, 0)
    while d < t.normalize():
        d += step
    return d


def compute(d: TenantData, t: pd.Timestamp, with_lineage: bool = False) -> pd.DataFrame:
    """One row per live account at `t`: model features, display fields, `sufficient`, and optionally `lineage`
    ({feature: [signal_id, ...]}) naming the signals each feature counted."""
    acc = live_accounts(d, t)
    out = pd.DataFrame(index=acc.index)
    s = d.signals[(d.signals["available_at"] <= t) & (d.signals["occurred_at"] <= t)
                  & d.signals["account_id"].isin(acc.index)]
    lineage: dict[str, pd.Series] = {}

    def window(kind_mask: pd.Series, days: int, name: str) -> None:
        w = s[kind_mask & (s["occurred_at"] > t - days * DAY)]
        out[name] = w.groupby("account_id").size().reindex(out.index, fill_value=0)
        if with_lineage:
            lineage[name] = w.groupby("account_id")["signal_id"].apply(list)

    # Product usage: latest 4 rollups per account; a restated rollup replaces the original for the same period.
    u = s[s["kind"] == "usage"].sort_values("generated_at").drop_duplicates("entity_key", keep="last")
    u = u.sort_values("period_start").groupby("account_id").tail(4)
    g = u.groupby("account_id")
    latest = g["num"].last().reindex(out.index)
    latest_end = g["occurred_at"].last().reindex(out.index)
    n = g.size().reindex(out.index, fill_value=0)
    prev_mean = ((g["num"].sum().reindex(out.index) - latest) / (n - 1)).where(n > 1)
    # Telemetry that stopped two months ago is not current usage; treat it as missing rather than as the last value.
    has = latest_end >= t - 56 * DAY
    out["has_usage"] = has.astype(int)
    change = (latest / prev_mean - 1).where(has & (prev_mean > 0))
    out["usage_change"] = change.clip(-1, 2).fillna(0.0)
    # No telemetry is unknown, not zero usage: fill with the typical account at the same moment, so a missing value
    # is neutral and `has_usage` alone carries "we can't see this account's usage".
    per_seat = (latest / acc["seats"].clip(lower=1)).where(has).clip(0, 1.5)
    out["usage_per_seat"] = per_seat.fillna(per_seat.median() if per_seat.notna().any() else 0.0)
    if with_lineage:
        lineage["usage_change"] = lineage["usage_per_seat"] = g["signal_id"].apply(list)

    # Tickets tagged as part of a product-wide incident are not evidence about this account.
    tickets = (s["kind"] == "ticket_created") & ~s["incident"]
    window(tickets, 30, "tickets_30d")
    window(tickets & s["urgent"], 30, "urgent_tickets_30d")
    window((s["kind"] == "ticket_csat") & (s["num"] == 0), 90, "bad_csat_90d")
    window(s["kind"] == "invoice_failed", 90, "invoice_failed_90d")
    window(s["kind"] == "email_bounce", 60, "email_bounces_60d")
    window(s["kind"] == "email_in", 90, "emails_in_90d")
    window(s["kind"] == "email_out", 90, "emails_out_90d")
    # With no outreach there is nothing to reply to: neutral (1.0), not "never replies" (0.0).
    out["reply_ratio_90d"] = (out["emails_in_90d"] / out["emails_out_90d"]).where(out["emails_out_90d"] > 0)
    out["reply_ratio_90d"] = out["reply_ratio_90d"].clip(0, 2).fillna(1.0)

    c = d.contacts[(d.contacts["arrived_at"] <= t) & d.contacts["account_id"].isin(out.index)]
    left = c[(c["inactive"] == 1) & (c["is_champion"] == 1)].sort_values("last_modified")
    left = left.drop_duplicates("contact_id")
    left = left[left["last_modified"] > t - 90 * DAY]
    out["champion_left_90d"] = left.groupby("account_id").size().reindex(out.index, fill_value=0).clip(upper=1)
    if with_lineage:
        lineage["champion_left_90d"] = left.groupby("account_id")["raw_id"].apply(lambda x: [f"raw:{i}" for i in x])

    # Renewal: the open renewal opportunity's close date if Salesforce has one, else the contract anniversary.
    o = d.opps[(d.opps["arrived_at"] <= t) & d.opps["account_id"].isin(out.index)].sort_values("last_modified")
    o = o.drop_duplicates("opp_id", keep="last")
    o = o[(o["is_closed"] == 0) & (o["close_date"] >= t.normalize())]
    open_close = o.groupby("account_id")["close_date"].min()
    monthly = acc["plan"] == "monthly"
    renewal = pd.Series({a: (open_close[a] if a in open_close.index and not monthly[a]
                             else _next_renewal(acc.at[a, "customer_since"], t, bool(monthly[a])))
                         for a in out.index}, dtype="datetime64[ns, UTC]")
    out["days_to_renewal"] = ((renewal - t.normalize()) / DAY).astype(int)
    out["renews_in_90d"] = (out["days_to_renewal"] <= 90).astype(int)
    out["is_monthly"] = monthly.astype(int)

    recent = s[s["occurred_at"] > t - 180 * DAY]
    active = recent[recent["kind"].isin(("usage", "ticket_created", "email_in", "email_out"))]["account_id"].unique()
    out["sufficient"] = out.index.isin(active)

    out = out.join(acc[["name", "owner_email", "arr", "plan", "seats"]])
    out["renewal_date"] = renewal.dt.strftime("%Y-%m-%d")
    if with_lineage:
        out["lineage"] = [{f: [int(x) if not isinstance(x, str) else x for x in lineage[f].get(a, [])]
                           for f in lineage} for a in out.index]
    return out


# How each feature is named and shown to a CSM.
LABELS = {
    "usage_change": "Active users vs previous 3 months", "usage_per_seat": "Share of seats active",
    "has_usage": "Product usage reported recently", "tickets_30d": "Support tickets (30 days)",
    "urgent_tickets_30d": "Urgent tickets (30 days)", "bad_csat_90d": "Bad satisfaction ratings (90 days)",
    "invoice_failed_90d": "Failed payments (90 days)", "email_bounces_60d": "Bounced emails (60 days)",
    "reply_ratio_90d": "Customer replies per CSM email (90 days)", "champion_left_90d": "Champion left (90 days)",
    "renews_in_90d": "Renewal within 90 days", "is_monthly": "Monthly plan",
}
PERCENT = {"usage_change", "usage_per_seat", "reply_ratio_90d"}
YES_NO = {"has_usage", "champion_left_90d", "renews_in_90d", "is_monthly"}


def fmt(feature: str, value: float) -> str:
    if feature in YES_NO:
        return "yes" if value else "no"
    if feature in PERCENT:
        return f"{value:+.0%}" if feature == "usage_change" else f"{value:.0%}"
    return f"{value:g}"
