"""The CSM's web app. Read-only over what the agent computed, plus approve / dismiss on drafts, and a verify page
that recomputes a score from the stored records to check it (without writing anything).

The tenant and CSM come from the signed session cookie, never from the URL or form. Every query filters on that
tenant, and anything belonging to another tenant is a 404, not a 403: the page should not even confirm it exists.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from radar import timeutil
from radar.config import settings
from radar.db import connect, init_db
from radar.drafts import DISMISS_REASONS
from radar.features import LABELS, fmt
from radar.score import verify

app = FastAPI(title="Renewal Radar")
app.add_middleware(SessionMiddleware, secret_key=settings.session_secret, same_site="lax", https_only=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


class NotLoggedIn(Exception):
    pass


@app.exception_handler(NotLoggedIn)
async def _to_login(request: Request, exc: NotLoggedIn):
    return RedirectResponse("/login", status_code=303)


def db() -> sqlite3.Connection:
    conn = connect()
    init_db(conn)
    return conn


def who(request: Request) -> tuple[str, str]:
    tenant, csm = request.session.get("tenant"), request.session.get("csm")
    if not tenant or not csm:
        raise NotLoggedIn()
    return tenant, csm


def header(conn: sqlite3.Connection, tenant: str, csm: str) -> dict:
    t = conn.execute("SELECT name, clock FROM tenant WHERE tenant_id=?", (tenant,)).fetchone()
    run = conn.execute("SELECT run_id, status, finished_at, clock FROM run WHERE tenant_id=? ORDER BY run_id DESC"
                       " LIMIT 1", (tenant,)).fetchone()
    pending = conn.execute("SELECT COUNT(*) FROM draft d JOIN account a ON a.tenant_id=d.tenant_id AND"
                           " a.account_id=d.account_id WHERE d.tenant_id=? AND a.owner_email=? AND"
                           " d.status='pending'", (tenant, csm)).fetchone()[0]
    return {"tenant_name": t["name"], "clock": t["clock"][:10], "csm": csm, "last_run": run, "pending": pending}


def render(request: Request, name: str, conn: sqlite3.Connection, **ctx) -> HTMLResponse:
    tenant, csm = who(request)
    return templates.TemplateResponse(request, name, {"h": header(conn, tenant, csm), **ctx})


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    conn = db()
    rows = conn.execute("SELECT t.tenant_id, t.name, a.owner_email, COUNT(*) n FROM tenant t JOIN account a"
                        " ON a.tenant_id=t.tenant_id WHERE a.is_test=0 AND a.owner_email IS NOT NULL"
                        " GROUP BY 1,2,3 ORDER BY 2,3").fetchall()
    orgs: dict[str, dict] = {}
    for r in rows:
        orgs.setdefault(r["tenant_id"], {"name": r["name"], "csms": []})["csms"].append(r["owner_email"])
    return templates.TemplateResponse(request, "login.html", {"orgs": orgs})


@app.post("/login")
def login(request: Request, tenant: str = Form(...), csm: str = Form(...)):
    # Demo login (no password): the point is that the session, not the URL, decides which org's data you see.
    conn = db()
    ok = conn.execute("SELECT 1 FROM account WHERE tenant_id=? AND owner_email=? LIMIT 1", (tenant, csm)).fetchone()
    if not ok:
        raise HTTPException(400, "unknown organisation or CSM")
    request.session.clear()
    request.session.update({"tenant": tenant, "csm": csm})
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/", response_class=HTMLResponse)
def worklist(request: Request, band: str | None = None):
    tenant, csm = who(request)
    conn = db()
    as_of = conn.execute("SELECT MAX(as_of) FROM score WHERE tenant_id=?", (tenant,)).fetchone()[0]
    rows = conn.execute(
        "SELECT s.*, a.name, a.arr FROM score s JOIN account a ON a.tenant_id=s.tenant_id AND a.account_id=s.account_id"
        " WHERE s.tenant_id=? AND s.as_of=? AND s.owner_email=? ORDER BY s.rank_for_csm",
        (tenant, as_of, csm)).fetchall()
    accounts = [dict(r) | {"reasons": json.loads(r["reasons"]), "features": json.loads(r["features"]),
                           "changes": json.loads(r["changes"] or "null")} for r in rows]
    counts = {b: sum(1 for a in accounts if a["band"] == b) for b in ("red", "yellow", "green", "insufficient")}
    shown = [a for a in accounts if band is None or a["band"] == band]
    model_id = rows[0]["model_id"] if rows else None
    return render(request, "worklist.html", conn, accounts=shown, counts=counts, band=band, as_of=as_of,
                  model_id=model_id)


@app.get("/accounts/{account_id}", response_class=HTMLResponse)
def account_page(request: Request, account_id: str):
    tenant, _ = who(request)
    conn = db()
    acct = conn.execute("SELECT * FROM account WHERE tenant_id=? AND account_id=?", (tenant, account_id)).fetchone()
    if acct is None:
        raise HTTPException(404)
    history = conn.execute("SELECT as_of, p_churn, band, run_id, model_id FROM score WHERE tenant_id=? AND"
                           " account_id=? ORDER BY as_of DESC", (tenant, account_id)).fetchall()
    latest = conn.execute("SELECT * FROM score WHERE tenant_id=? AND account_id=? ORDER BY as_of DESC LIMIT 1",
                          (tenant, account_id)).fetchone()
    detail, events = [], {}
    if latest:
        feats, contrib = json.loads(latest["features"]), json.loads(latest["contributions"])
        lineage = json.loads(latest["lineage"])
        signal_ids = [i for ids in lineage.values() for i in ids if isinstance(i, int)]
        if signal_ids:
            q = ",".join("?" * len(signal_ids))
            for s in conn.execute(f"SELECT signal_id, raw_id, kind, occurred_at, available_at, matched_by, num, attrs"
                                  f" FROM signal WHERE tenant_id=? AND signal_id IN ({q})", (tenant, *signal_ids)):
                events[s["signal_id"]] = dict(s) | {"attrs": json.loads(s["attrs"])}
        for f, label in LABELS.items():
            ids = lineage.get(f, [])
            if f == "reply_ratio_90d":
                ids = lineage.get("emails_in_90d", []) + lineage.get("emails_out_90d", [])
            detail.append({"feature": f, "label": label, "value": fmt(f, feats[f]), "contribution": contrib[f],
                           "events": [events[i] for i in ids if isinstance(i, int) and i in events],
                           "raw_ids": [int(i.split(":")[1]) for i in ids if isinstance(i, str)]})
        detail.sort(key=lambda d: -d["contribution"])
    drafts = conn.execute("SELECT * FROM draft WHERE tenant_id=? AND account_id=? ORDER BY draft_id DESC",
                          (tenant, account_id)).fetchall()
    return render(request, "account.html", conn, acct=acct, latest=latest, history=history, detail=detail,
                  reasons=json.loads(latest["reasons"]) if latest else [],
                  changes=json.loads(latest["changes"] or "null") if latest else None,
                  features=json.loads(latest["features"]) if latest else {},
                  intercept=json.loads(latest["contributions"])["intercept"] if latest else None,
                  drafts=[dict(d) | {"inputs": json.loads(d["inputs"])} for d in drafts],
                  merged=json.loads(acct["merged_ids"]))


@app.get("/accounts/{account_id}/verify", response_class=HTMLResponse)
def verify_page(request: Request, account_id: str):
    tenant, _ = who(request)
    conn = db()
    acct = conn.execute("SELECT * FROM account WHERE tenant_id=? AND account_id=?", (tenant, account_id)).fetchone()
    if acct is None:
        raise HTTPException(404)
    return render(request, "verify.html", conn, acct=acct, v=verify(conn, tenant, account_id))


@app.get("/events/{raw_id}", response_class=HTMLResponse)
def event_page(request: Request, raw_id: int):
    tenant, _ = who(request)
    conn = db()
    ev = conn.execute("SELECT * FROM raw_event WHERE tenant_id=? AND raw_id=?", (tenant, raw_id)).fetchone()
    if ev is None:
        raise HTTPException(404)
    sig = conn.execute("SELECT * FROM signal WHERE tenant_id=? AND raw_id=?", (tenant, raw_id)).fetchone()
    return render(request, "event.html", conn, ev=ev, sig=sig, body=json.dumps(json.loads(ev["body"]), indent=2))


@app.get("/models/{model_id}", response_class=HTMLResponse)
def model_page(request: Request, model_id: int):
    tenant, _ = who(request)
    conn = db()
    m = conn.execute("SELECT * FROM model_version WHERE tenant_id=? AND model_id=?", (tenant, model_id)).fetchone()
    if m is None:
        raise HTTPException(404)
    params = json.loads(m["params"])
    weights = sorted(({"label": LABELS[f], "feature": f, "coef": c, "mean": mu, "std": sd}
                      for f, c, mu, sd in zip(params["features"], params["coef"], params["mean"], params["std"])),
                     key=lambda w: -abs(w["coef"]))
    # CSM feedback on this model's reds: how drafts written from its scores were decided.
    feedback = conn.execute(
        "SELECT d.status, d.dismiss_reason, COUNT(*) n FROM draft d JOIN score s ON s.tenant_id=d.tenant_id AND"
        " s.account_id=d.account_id AND s.as_of=d.as_of WHERE d.tenant_id=? AND s.model_id=?"
        " GROUP BY d.status, d.dismiss_reason ORDER BY n DESC", (tenant, model_id)).fetchall()
    return render(request, "model.html", conn, m=m, weights=weights, intercept=params["intercept"],
                  training=json.loads(m["training"]), gate=json.loads(m["gate"] or "null"),
                  feedback=[dict(f) | {"label": DISMISS_REASONS.get(f["dismiss_reason"] or "", "")} for f in feedback])


@app.get("/drafts", response_class=HTMLResponse)
def drafts_page(request: Request):
    tenant, csm = who(request)
    conn = db()
    rows = conn.execute("SELECT d.*, a.name FROM draft d JOIN account a ON a.tenant_id=d.tenant_id AND"
                        " a.account_id=d.account_id WHERE d.tenant_id=? AND a.owner_email=?"
                        " ORDER BY d.status != 'pending', d.draft_id DESC LIMIT 100", (tenant, csm)).fetchall()
    drafts = [dict(r) | {"inputs": json.loads(r["inputs"]),
                         "mailto": f"mailto:{r['to_email'] or ''}?subject={quote(r['subject'])}"
                                   f"&body={quote(r['body'])}"}
              for r in rows]
    return render(request, "drafts.html", conn, drafts=drafts, reasons=DISMISS_REASONS)


@app.post("/drafts/{draft_id}/{action}")
def decide(request: Request, draft_id: int, action: str, reason: str | None = Form(None)):
    tenant, csm = who(request)
    if action not in ("approve", "dismiss"):
        raise HTTPException(404)
    if action == "dismiss" and reason not in DISMISS_REASONS:
        raise HTTPException(400, "choose a reason for dismissing")
    conn = db()
    owned = conn.execute("SELECT 1 FROM draft d JOIN account a ON a.tenant_id=d.tenant_id AND a.account_id=d.account_id"
                         " WHERE d.tenant_id=? AND d.draft_id=? AND a.owner_email=?",
                         (tenant, draft_id, csm)).fetchone()
    if owned is None:
        raise HTTPException(404)
    conn.execute("UPDATE draft SET status=?, decided_at=?, decided_by=?, dismiss_reason=? WHERE draft_id=? AND"
                 " status='pending'", ("approved" if action == "approve" else "dismissed", timeutil.now(), csm,
                                       reason if action == "dismiss" else None, draft_id))
    return RedirectResponse("/drafts", status_code=303)


@app.get("/runs", response_class=HTMLResponse)
def runs_page(request: Request):
    tenant, _ = who(request)
    conn = db()
    runs = []
    for r in conn.execute("SELECT * FROM run WHERE tenant_id=? ORDER BY run_id DESC LIMIT 60", (tenant,)):
        stats = json.loads(r["stats"] or "{}")
        res = lambda k: (stats.get(k) or {}).get("result") or {}  # noqa: E731
        ingested = sum(v.get("inserted", 0) for v in res("ingest").values()) if res("ingest") else 0
        runs.append(dict(r) | {"ingested": ingested, "resolved": res("resolve").get("resolved", 0),
                               "score": res("score"), "drafts": res("drafts"), "notify": res("notify"),
                               "seconds": round(sum(v.get("seconds", 0) for v in stats.values()), 1)})
    return render(request, "runs.html", conn, runs=runs)


@app.get("/notifications", response_class=HTMLResponse)
def notifications_page(request: Request):
    tenant, csm = who(request)
    conn = db()
    rows = conn.execute("SELECT * FROM notification WHERE tenant_id=? AND to_email=? ORDER BY as_of DESC LIMIT 50",
                        (tenant, csm)).fetchall()
    return render(request, "notifications.html", conn, alerts=rows)
