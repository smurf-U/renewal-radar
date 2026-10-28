# Solution brief — Renewal Radar

*What I built for the VP of Customer Success, and why. This is the source for the slide deck. It merges the one-page brief written before any code (first git commit,* `37e5b50`*) with what was then built; section 8 lists what changed between the two.*

## 1. The actual problem

The VP asked for a red/yellow/green dashboard and automatic emails. The underlying problem: **every Monday a CSM with \~120 accounts has to pick who to call, and today they guess.** The two lost renewals had warning signs in Zendesk and product usage, but nobody joined those sources up or looked in time. So the CSM needs a ranked list of who to call this week, with the reason next to each account.

The thing to optimise is not "a score for every account". It is **the quality of the top of each CSM's list, early enough to act.**

## 2. What I built

1. **A Monday worklist per CSM.** Each account gets a probability of churning in the next 90 days, a colour band, its top 3 reasons, and what changed since last week. Accounts are ranked by that probability.

   | Band | Probability of churn within 90 days |
   | --- | --- |
   | Red | ≥ 25% |
   | Yellow | 10–25% |
   | Green | &lt; 10% |
   | Insufficient data | too little data to score |

2. **A model fitted on the data.** A logistic regression per customer organisation, trained on three years of history from all five sources. Each reason shown to the CSM is an exact part of the score, not a guess added afterwards. That is why I chose it over gradient boosting, whose explanations are approximations.

3. **A scheduled agent.** Runs every day without anyone triggering it: loads new data, rescores every account, retrains each org's model weekly behind a validation gate, works out what changed since the week before, drafts an outreach email for each account that turned red, and alerts the CSM. **A CSM approves or dismisses every draft, and says why when dismissing;** the system only ever emails the CSM, never the customer.

4. **Traceability.** Every score links to the run and model version that produced it, and to the original source records its reasons came from. A verify page recomputes the score from those records and shows that every value matches.

5. **Multiple customer organisations.** I read "multiple customer organisations use this system" as several companies using the product, each with its own CSMs, accounts and data. The demo has four. Their data is kept separate, and each has its own model.

## 3. Where I disagree with the request

- **No automatic emails to customers.** Some "red" accounts are not actually leaving. An automatic "we're worried about you" email to a happy customer, sent around the CSM who owns the relationship, does damage. The system drafts; the CSM decides. Automation earns autonomy once its measured precision justifies it, not before.
- **A colour alone doesn't tell a CSM what to do.** The worklist adds a ranking and the reasons.
- **"Health" needs a definition.** The model predicts something checkable: churn within 90 days.
- **"Not enough data" is not green.** An account with almost no data is shown as such, not as healthy. Silence is often the signal.

## 4. High-level design (HLD)

```mermaid
flowchart LR
    GEN[[Synthetic data generator]] --> LAND[(Landing files<br/>per org, per source)]

    subgraph AGENT["Scheduled agent (no human trigger)"]
        direction TB
        A1[Load new records] --> A2[Match events<br/>to accounts]
        A2 --> A3[Point-in-time<br/>features]
        A3 --> A4[Score with the<br/>org model]
        A4 --> A5[What changed<br/>since last week]
        A5 --> A6[Draft email + alert<br/>the CSM for newly red]
    end

    LAND --> A1
    AGENT --> DB[(SQLite<br/>every row has tenant_id)]
    DB --> WEB[Web app<br/>read-only]
    WEB --> CSM((CSM))
    CSM -- approve / dismiss --> WEB
    A6 -. optional .-> LLM[Claude API]
```

| Component | Responsibility | Tech |
| --- | --- | --- |
| Generator | 4 orgs, 5,000 accounts, \~220k messy events across Salesforce, Zendesk, Gmail, product, Stripe | Python, Faker for names and text |
| Agent | All computation, on a schedule; every run recorded | Python worker loop |
| Model | Churn probability within 90 days, per org | scikit-learn logistic regression |
| Store | Raw records, matched signals, scores, drafts, runs | SQLite (WAL) |
| Web app | Worklist, account evidence, drafts, runs, model | FastAPI + server-rendered HTML |
| Drafting | Outreach email from computed facts only | Claude API, template fallback |

### Key HLD decisions

- **Two processes, one database.** The agent computes; the web app only reads what was stored. So everything a CSM sees was computed and saved by a run, which is what makes it traceable. The one exception, verify, recomputes a score to check it and writes nothing.
- **The LLM writes; it never scores.** Scores and reasons come from the fitted model. Claude only turns the computed facts into a draft email, and the draft stores exactly what it was given.
- **One command to run:** `docker compose up` starts the agent and the web app on a shared volume.

## 5. Low-level design (LLD)

### 5.1 Data model

| Layer | Tables | Key rule |
| --- | --- | --- |
| As received | `raw_event`, `quarantine` | Original body, never modified. Natural key per source removes duplicates. Keeps **when it happened** and **when it arrived**. |
| Salesforce state | `sf_account_version`, `sf_contact_version`, `sf_opportunity_version` | Every version kept, so "what did we know on date X" has an answer. |
| Identity | `account_alias`, `account` | Every Salesforce id (duplicates too) maps to one canonical account. |
| Per account | `signal` | One typed fact (ticket opened, invoice failed, usage period…) → its raw record, plus `available_at`. |
| Results | `model_version`, `score`, `draft`, `run` | Each score records its run, model, features, contributions, source signal ids and what changed. Append-only. |

Every table has `tenant_id`; every index starts with it.

### 5.2 One agent run (per org, per day)

```mermaid
sequenceDiagram
    participant W as Worker
    participant F as Landing files
    participant DB as SQLite
    participant L as Claude (optional)

    W->>DB: Create run row (status = running)
    W->>F: Read each source from its cursor up to the run date
    W->>DB: Insert new records, skip duplicates, quarantine malformed lines
    W->>DB: Load Salesforce records into version tables
    W->>DB: Rebuild identity from Salesforce versions
    W->>DB: Match pending and parked events into signals

    alt Already scored at this date
        W->>W: Skip scoring, drafts and alerts
    else Not scored yet
        alt Model trained less than a week ago
            W->>DB: Load current model
        else Model a week old
            W->>DB: Fit candidate without the latest 3 labelled snapshots
            W->>DB: Compare top-10 precision of candidate and current model on them
            W->>DB: Save candidate as active if at least as good, else as rejected
        else No model, enough history
            W->>DB: Train and save model (JSON)
        else No model, not enough history
            W->>W: Stop here: org is loaded but not scored
        end
        W->>DB: Compute features, probability, band, rank, reasons, week-over-week change
        W->>DB: Save scores, find accounts newly red

        loop Each newly red account without a pending draft
            W->>DB: Read reasons, changes, recent ticket subjects
            alt API key set
                W->>L: Send computed facts
                alt Success
                    L-->>W: Subject and body
                else Error or refusal
                    W->>W: Use template
                end
            else No API key
                W->>W: Use template
            end
            W->>DB: Save draft (status = pending)
        end

        loop Each CSM with newly red accounts, not yet alerted for this date
            opt SMTP configured
                W->>W: Send alert email
            end
            W->>DB: Save alert (smtp or stored)
        end
    end

    W->>DB: Update run (ok or failed, step counts, timings, error)
```

A run is safe to repeat for the same date. A failed run is retried the next tick; a good one moves the date forward.

### 5.3 Matching events to accounts

| Source | Identifies the customer by | Matched through |
| --- | --- | --- |
| Product | workspace id | `Workspace_Id__c` on the Salesforce account |
| Stripe | customer id | `Stripe_Customer_Id__c` (sometimes filled in months later) |
| Zendesk, Gmail | email address | Salesforce contact email, then company domain |

An event whose key hasn't arrived yet is parked and retried; once matched, it only counts from when the key arrived. Personal email domains are never guessed. Duplicate Salesforce accounts are merged; test accounts are excluded.

### 5.4 Features (12, all point-in-time)

- **Product:** change in active users vs previous 3 months, share of seats active, usage reported recently.
- **Zendesk:** tickets and urgent tickets in 30 days (incident-tagged tickets excluded), bad satisfaction ratings in 90 days.
- **Stripe:** failed payments in 90 days.
- **Gmail:** bounces in 60 days, customer replies per CSM email in 90 days.
- **Salesforce:** champion left in 90 days, renewal inside the 90 days, monthly plan.

Features for date `t` only use records that had **arrived** by `t`, in training and live, so history is never judged with data the system couldn't have had.

### 5.5 Model and reasons

- **Label:** churn (renewal Closed Lost, subscription cancelled, or account marked Churned) within 90 days of `t`.
- **Training rows:** a snapshot every 4 weeks over history; rows whose 90-day outcome isn't known yet are left out.
- **Model:** standardised features, L2-regularised logistic regression, stored as JSON numbers, not a pickle.
- **Reasons:** contribution of each feature = weight × standardised value; they add up exactly to the score. A reason is shown only when the value itself is a risk (≥ 1 ticket, usage down ≥ 10%…).
- **Weekly retraining:** a candidate is fitted without the 3 most recent labelled snapshots, then it and the current model rank those snapshots. It replaces the current model only if its CSM top-10 precision is at most 2 points lower; then it is refitted on everything. Otherwise it is stored as `rejected` and the current model stays.
- **What changed:** compared with the score a week earlier; the change in score is the sum of the changes in contributions. If the model was retrained in between, last week's stored feature values are re-scored with the current model, so the comparison stays exact.

### 5.6 Web app

| Page | Shows |
| --- | --- |
| `/` | The signed-in CSM's accounts, ranked: band, probability, reasons, change, ARR, renewal |
| `/accounts/{id}` | Score, what changed, every feature with its contribution and source records, score history, drafts |
| `/accounts/{id}/verify` | Recomputes the latest score from the stored source records and the stored model; shows stored vs recomputed for every value |
| `/events/{id}` | One original source record exactly as received, with when it happened, arrived and was loaded |
| `/models/{id}` | The model's weights, training window, validation gate result, and CSM feedback on its reds (dismiss reasons) |
| `/drafts` | Pending drafts: approve (opens in the CSM's mail client) or dismiss with a reason |
| `/notifications` | The CSM's alerts: which accounts turned red, why, links to the drafts |
| `/runs` | Every agent run with its trigger (schedule / startup / cli), counts, timings and errors |

The org comes from the signed session, never the URL; another org's account or record returns 404.

**How a CSM uses it.** The CSM never touches the worker. The two meet only through the database: the worker writes, the web app reads. The one thing a CSM changes is a draft's status.

```mermaid
sequenceDiagram
    actor C as CSM
    participant M as Email inbox
    participant Web as Web app
    participant DB as SQLite

    opt SMTP configured
        M-->>C: Alert from the worker run (newly red accounts, links)
    end

    C->>Web: Sign in (org and email)
    Web->>DB: Read latest scores for this CSM in this org
    Web-->>C: Worklist ranked by risk, band, top reasons

    C->>Web: Open an account
    Web->>DB: Read score, reasons, what changed, features, lineage
    Web-->>C: Account page

    opt Check a reason
        C->>Web: Open source record
        Web->>DB: Read raw event (same org only)
        Web-->>C: Original Zendesk, Stripe, Gmail, usage or Salesforce record
    end

    opt Verify the score
        C->>Web: Verify
        Web->>DB: Read stored records, Salesforce versions and the model version
        Web->>Web: Recompute features and probability as of the score date
        Web-->>C: Stored vs recomputed for every value (nothing written)
    end

    C->>Web: Open drafts
    Web->>DB: Read pending drafts for this CSM
    Web-->>C: Draft with the facts it was built from

    alt Approve
        C->>Web: Approve
        Web->>DB: Mark draft approved (who, when)
        Web-->>C: Open draft in the CSM mail client
        Note over C: CSM reviews and sends it themselves
    else Dismiss
        C->>Web: Dismiss with a reason (not at risk, already in contact, wrong reasons, other)
        Web->>DB: Mark draft dismissed (who, when, reason)
    end
```

## 6. How I know it works

Trained on older data, tested on Jan–Jun 2026, which the model never saw:

| Customer org | Real churners in a CSM's top 10: **model** | Sort by renewal date |
| --- | --- | --- |
| northwind | **16%** | 8% |
| bluefin | **24%** | 7% |
| cedar | **21%** | 8% |
| harbor | **18%** | 8% |

The VP's two lost renewals, planted in the data, turn red **36 and 43 days** before they churned. 37 automated tests cover duplicates, late data, matching, point-in-time features, org isolation, the agent's retries, the retrain gate and verify.

## 7. What I need from the business

- **A definition of churn:** is downgrade or contraction churn? What about a late renewal, or a switch from annual to monthly?
- **Labelled history:** renewal outcomes, with dates, for the last 2–3 years. The model is only as good as these labels.
- **CSM capacity:** how many proactive calls per week. This sets the top-k we optimise for.
- **The two lost renewals:** account IDs, so we can backtest whether and when the system would have flagged them.
- **Contact policy:** who may email customers, and under what consent or compliance constraints.
- **Tenant data policy:** may a pooled model learn across customers? I assume no.
- **Source ownership:** which systems are authoritative for account identity (domain, Stripe ID, workspace ID).

## 8. Planned before coding vs built

The pre-code brief set the build order: realistic messy data → ingestion and identity resolution → point-in-time features → model and backtest, with the UI last. If the backtest could not beat "sort by renewal date", nothing on top of it would matter. That order was kept.

| Planned before coding | What was built | Why |
| --- | --- | --- |
| Calibrated probability | Plain logistic regression probability | Close enough to use for the bands; calibration skipped to keep scope basic |
| ARR at risk per account | ARR shown next to each account | Not needed to rank or explain |
| Weekly retraining behind a validation gate | Built as planned: weekly candidate, promoted only if it ranks at least as well | A model trained once goes stale as new outcomes arrive |
| Gradient-boosting comparison | Not run | Logistic regression already beats the baseline 2–3×, with exact reasons |
| Dismiss reasons stored as feedback | Built: a reason is required to dismiss; counts shown per model | A CSM's "not at risk" is the cheapest measure of false reds |
| "Verify" button that recomputes a value | Built: recomputes the whole score from stored records and compares | Proves the stored numbers, not just links to them |
| — | Week-over-week "what changed" | Added: tells the CSM why an account moved |
| — | Alert email to the CSM | Added: drafts alone rely on the CSM opening the app; the alert keeps "nothing slips" |