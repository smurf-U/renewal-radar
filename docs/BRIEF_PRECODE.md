# Solution brief — Renewal Radar

*Written before any code. One page.*

## What the actual problem is

The VP described a solution (a red/yellow/green dashboard plus auto-emails). The underlying problem is different:
**every Monday a CSM with ~120 accounts has to decide which 5–10 to spend their week on, and today that decision ignores
the evidence that already exists.** The two lost renewals were not a dashboard problem; the signals were in Zendesk and
product usage, but no one joined them up, ranked them against the rest of the book, or looked in time.

So the thing to optimise is not "a score for every account". It is **the quality of the top of each CSM's list, early
enough to act**, and a reason attached to every entry so the CSM knows what to say when they call.

## What I will build

1. **A ranked Monday worklist per CSM.** Each account gets a calibrated probability of churning in the next 90 days, its
   ARR at risk, and the 3 drivers that moved it ("weekly active users down 45% vs prior 8 weeks", "3 urgent tickets in
   30 days", "champion contact deactivated"). The colour bands are still there, because the VP asked for them, but they
   are defined by the model's probability, not by hand-tuned rules.
2. **A model fitted on the data.** It is a per-tenant, regularised logistic regression on point-in-time features from
   all five sources. I chose it over gradient boosting because its per-feature contributions are exact, which is what
   makes "why is this red?" answerable. The README shows the gradient-boosting comparison.
3. **An unattended agent.** On a schedule, it ingests whatever has arrived, resolves identities, recomputes features,
   rescores, retrains weekly behind a validation gate, and **drafts** outreach for accounts that newly crossed into
   high risk. **A CSM approves or dismisses every draft.** Dismiss reasons are stored as feedback.
4. **Traceability.** Every number a CSM sees links to a run, a model version and a feature snapshot. Every feature links
   to the raw source events it was computed from. A "verify" action recomputes the value from those events and checks
   that it matches.
5. **Multi-tenant from the first table.** Every row carries `tenant_id`. The tenant comes from the session, never from
   the URL. Models are trained per tenant, so no customer's data trains another customer's model.

**Built first:** realistic messy data → ingestion and identity resolution → point-in-time features → model and
backtest. The UI comes last; if the backtest cannot beat "sort by renewal date", nothing on top of it matters.

## Where I disagree with the request

- **No automatic emails to customers.** A false positive emails a happy customer saying "we're worried about you",
  bypassing the person who owns the relationship. At realistic precision, a meaningful share of "red" accounts are not
  actually leaving. The system drafts and the CSM sends. Automation earns autonomy once its measured precision justifies
  it, not before.
- **A health score alone does not change Monday morning.** A colour without a reason or a ranking is the same
  spreadsheet guess. The deliverable is a ranked list with reasons.
- **"Health" needs a definition.** I predict a concrete, checkable outcome: *non-renewal or cancellation within 90 days*.
  "Health" is otherwise unfalsifiable.
- **"Not enough data" is not green.** Accounts with almost nothing are flagged as low-coverage, not silently scored as
  healthy. Silence is often the signal.

## What I need from the business that I was not given

- **A definition of churn:** is downgrade or contraction churn? What about a late renewal, or a switch from annual to monthly?
- **Labelled history:** renewal outcomes, with dates, for the last 2–3 years. The model is only as good as these labels.
- **CSM capacity:** how many proactive calls per week. This sets the top-k we optimise for.
- **The two lost renewals:** account IDs, so we can backtest whether and when the system would have flagged them.
- **Contact policy:** who may email customers, and under what consent or compliance constraints.
- **Tenant data policy:** may a pooled model learn across customers? I assume no.
- **Source ownership:** which systems are authoritative for account identity (domain, Stripe ID, workspace ID).
