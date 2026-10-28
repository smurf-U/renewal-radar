# Renewal Radar

A Monday worklist for CSMs: which accounts are likely to churn in the next 90 days, why, and a draft email for the ones that just turned red, with an alert to the CSM so nothing slips. Built for the POC.

- docs/BRIEF.md: the solution brief, with the high-level and low-level design (the deck's source). The one-page version written before any code is the first commit (`37e5b50`); section 8 lists what changed since.
- docs/EVALUATION.md: the generated evaluation report

## Run it

With Docker (one command), then open http://localhost:8000:

```bash
docker compose up -d --build
```

- **Clock modes.** The synthetic data runs to 31 Dec 2026.
  - **Demo (default):** `RADAR_CLOCK_STEP_DAYS=1`. Every tick (`RADAR_WORKER_INTERVAL_SECONDS`, default 300) moves the system date one day, so the data is used up in about 7 hours.
  - **Real daily:** `RADAR_CLOCK_STEP_DAYS=0`. Follows the real calendar: one run per real day.
- **It keeps running.** `worker` and `web` restart on their own after a crash or a Docker restart. On a Mac, turn on Docker Desktop → Settings → General → "Start Docker Desktop when you sign in" so this survives a reboot. A manual `docker compose stop` is respected; `docker compose up -d` starts it again from the saved date.
- **Optional:** `ANTHROPIC_API_KEY` (Claude writes the drafts) and `RADAR_SMTP_HOST`/`_PORT`/`_USER`/`_PASSWORD`/`_FROM`(CSM alerts are emailed; without them, alerts are kept on the app's Alerts page).

Without Docker:

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/radar generate     # synthetic data: 4 customer orgs, 5,000 accounts, ~220k events
.venv/bin/radar run          # load, match, train, score, draft and alert for every customer org at the start date
.venv/bin/radar worker &     # the unattended agent: one simulated day per tick (RADAR_WORKER_INTERVAL_SECONDS)
.venv/bin/uvicorn radar.web.app:app --port 8000
.venv/bin/radar evaluate     # writes docs/EVALUATION.md
.venv/bin/pytest             # 37 tests
```

Drafts are written by Claude (`claude-opus-5-5`, low effort) if `ANTHROPIC_API_KEY` is set, otherwise by a template.

## How I know it works

From docs/EVALUATION.md, trained on older data and tested on Jan–Jun 2026, which the model never saw:

| Customer org | Churn rate | Real churners in a CSM's top 10: **model** | Sort by renewal date |
| --- | --- | --- | --- |
| northwind | 3.2% | **16.2%** | 8.2% |
| bluefin | 3.7% | **23.5%** | 6.9% |
| cedar | 3.4% | **21.4%** | 8.1% |
| harbor | 2.8% | **17.8%** | 7.8% |

- About 1 in 5 accounts the model puts in a CSM's top 10 really churns within 90 days: 2–3× better than sorting by renewal date, and 5–6× better than random.
- The VP's two lost renewals (planted in the data) turn red **36 and 43 days** before they churned, with reasons like "Only 22% of seats active", "Champion marked inactive in Salesforce", "2 bad satisfaction ratings in 90 days".
- A CSM gets about 1–3 reds out of \~120 accounts; 23–62% of reds really churn, depending on the org. That fits a CSM's weekly capacity, so I kept the 25% / 10% thresholds.
- **Honest limitation:** the model leans mostly on renewal timing and seat usage. Ticket and email signals are real in the data (churners file about 1.6× as many tickets per year) but carry small weights, because they are sparse per account.

## What I decided

The assignment left eight things open. Each one below: the decision, what I rejected, and what it costs.

### 1. Stack

**Python, SQLite, scikit-learn, FastAPI with server-rendered HTML, Claude API for drafts.**

- One language from data generation to UI, so the whole system is readable in one pass.
- Faker (pinned, seeded per org) for company and person names, job titles, ticket subjects and email text. That text is filler: no feature reads it, so the churn signal comes only from what the system measures.
- SQLite because the data (\~220k events) fits easily, and the system runs with one command and no database server.
- Server-rendered pages instead of a JavaScript app: the screens are lists and detail pages, nothing interactive enough to need a frontend framework.
- **Cost:** SQLite allows one writer at a time. Fine for one agent process; it is the first thing to replace at 10x.

### 2. Architecture

**Two processes sharing one database: a scheduled agent that does all computation, and a web app that only reads.**

- Rejected: one process with a scheduler thread inside the web app. A slow scoring run would then slow the pages, and a web restart would kill a run halfway.
- Because the web app never computes anything, everything a CSM sees is a stored result of a run. That is what makes the traceability requirement true by construction. The one exception is the verify page, which recomputes a score from the stored records to prove it matches, and writes nothing.
- **Cost:** two things to deploy instead of one.

### 3. Data model

Three layers, each traceable to the one before:

| Layer | Tables | Rule |
| --- | --- | --- |
| As received | `raw_event`, `quarantine` | The original record, never modified. Broken records kept with the reason. |
| Per account | `signal`, Salesforce `*_version` tables | One typed fact per account (ticket opened, invoice failed…), each pointing at its raw record. |
| Results | features, scores, drafts | Each row records the run and model version that produced it. |

- Every table has `tenant_id`, and every lookup filters on it.
- Every record keeps **when it happened** and **when it arrived**. Features use arrival, so a test on history only uses what the system could actually have known on that date.
- **Cost:** storing raw records plus derived tables roughly doubles storage. Worth it: anything can be rebuilt or explained from the raw layer.

### 4. How account state is represented

**There is no mutable "health" field. An account's state is computed from its event history as of a date.**

- Salesforce records (account, contacts, renewals) are kept as versions, not overwritten, so "what did we know on 1 March?" has an answer.
- Scores are appended per run, never updated. The current state is the latest score; the history shows when an account turned red.
- Rejected: one row per account updated in place. Simpler, but it can't answer "why was this red last week?" and makes training on history impossible.

### 5. What the model predicts

**The probability that an account churns within the next 90 days.** Churn means the renewal opportunity is Closed Lost, or the subscription is cancelled.

- Rejected: a "health score" with no outcome behind it. It can't be checked, so it can't be wrong, so it can't be trusted.
- 90 days because that is roughly how long a CSM needs to change a renewal's outcome.
- Logistic regression, one per customer organisation, on 12 features from all five sources. Each reason shown to the CSM is an exact part of the score: the contributions plus the baseline add up to the log-odds.
- An annual account can only churn at its renewal, so the model uses "renewal falls inside the 90 days", not a straight-line count of days to renewal.
- The model is stored as plain JSON numbers (weights, means, spreads) with its training window, viewable in the app.
- **Edge case:** a snapshot from last month has no 90-day outcome yet. Those rows are left out of training instead of being treated as "didn't churn".
- **Edge case:** a positive contribution only means "riskier than average". A reason is shown only when the value itself is a problem; otherwise an annual account would be told "Monthly plan" because monthly accounts churn less.

### 6. How the unattended work is triggered

**A long-running worker (**`radar worker`**) runs the pipeline for every customer org on a fixed interval.**

- A human deploys it once (`docker compose up -d`). Every run after that is started by the worker's schedule and logged as `trigger=schedule` on the runs page; the container's first run is logged as `startup`, runs by hand as `cli`. Nobody presses "run" each Monday. Docker restarts the worker after a crash or reboot. When the synthetic data ends (31 Dec 2026) it keeps ticking with nothing new to do.

- Rejected: cron (an extra moving part to deploy), and triggering on every incoming event (complex, and scores don't need to change by the minute).

- Each run is safe to repeat: loading resumes from where it stopped and skips duplicates. A crashed run is fixed by running again.

- Every run is recorded (counts, timings, errors) in the `run` table.

- **What the agent does with a run:** scores every account, compares each one with its score a week earlier, names the signals that moved it ("Share of seats active: 61% → 25%"), drafts outreach for accounts that newly turned red, and sends each CSM one alert listing their newly red accounts (emailed if SMTP is set, otherwise kept on the Alerts page). The comparison is exact: a score is the sum of its contributions, so the change in score is the sum of the changes.

- **Demo clock:** the data runs to 31 Dec 2026, and the system's date starts at 5 Oct 2026. Each run moves the date forward one day, so new data keeps arriving in the live demo as it would from real sources.

### 7. How it is evaluated

| What | How |
| --- | --- |
| Model | Trained on older data, tested on the most recent period. **Main metric: how many real churners are in each CSM's top 10**, because that's how many calls a CSM can make. Compared with "sort by renewal date". |
| The two lost renewals | Planted in the data; the test checks how many days before renewal they were flagged. |
| Pipeline | Tests for duplicates, late and out-of-order data, broken lines, matching, and separation between customer orgs. |
| Data | The generator writes a truth file (never read by the system) to check matching and churn labels. |

### 8. Multiple customer organisations

Four customer orgs (Northwind, Bluefin, Cedar, Harbor), each with its own CSMs, accounts, data quirks and model. The org comes from the login session, never from the URL.

## Edge cases handled

| Edge case | Handling | Status |
| --- | --- | --- |
| Same record delivered twice | Natural key per source; second copy skipped and counted | ✅ |
| Records arrive late or out of order | Every record keeps arrival time; features use what had arrived | ✅ |
| Broken / truncated lines | Quarantined with the reason; later lines still load | ✅ |
| Usage report corrected later | Both kept; the later one wins | ✅ |
| Customer named differently in each source | Matched through Salesforce keys | ✅ |
| Matching key arrives months later | Event kept and retried; counted only from when the key arrived | ✅ |
| Ticket from a personal Gmail address | Never guessed; kept as unattributable | ✅ |
| Duplicate Salesforce accounts | Merged onto the oldest | ✅ |
| Internal test accounts | Excluded | ✅ |
| ARR stored as text ("$12,340.00") | Parsed | ✅ |
| Same customer domain in two customer orgs | Kept separate | ✅ |
| Accounts with almost no data | No usage, tickets or emails in 180 days → "insufficient data", not green | ✅ |
| Product outage: every account files tickets | Tickets tagged as part of an incident are not counted | ✅ |
| Recent snapshots without a known outcome | Left out of training | ✅ |
| No product telemetry for an account | Treated as unknown (neutral), not as zero usage | ✅ |
| New customer org with no history yet | Data loads; scoring is skipped with a reason until there is history | ✅ |
| Same day run twice | Second run scores nothing and drafts nothing | ✅ |
| A run fails halfway | Recorded with the error; the agent retries the same day next tick | ✅ |
| Account still red on the next run | No second draft while one is pending | ✅ |
| LLM unavailable, refuses or errors | Template draft instead; the run never fails because of drafting | ✅ |
| A CSM with several accounts turning red at once | One alert listing them all, not one email per account | ✅ |
| Nothing newly red today | No alert sent | ✅ |
| Alert email fails (SMTP down) | Recorded on the alert with the error; the run still succeeds | ✅ |
| Model retrained between two scores | Last week's stored feature values are re-scored with the current model, so the drivers stay exact | ✅ |
| Weekly retrain produces a worse model (bad week of data) | Gate rejects it: stored as `rejected`, the current model keeps scoring, next try a week later | ✅ |
| Retrain fails (not enough labelled history before validation) | Recorded in the run's stats; scoring continues with the current model | ✅ |
| CSM dismisses a draft without saying why | Refused: a reason is required, so dismissals are usable as feedback | ✅ |
| Stored score no longer matches the source records | The verify page marks each mismatching value | ✅ |

## From brief to build

The brief was written before any code (first commit, `37e5b50`; merged into docs/BRIEF.md, section 8). What changed while building, and why:

- **Kept simple:** no gradient-boosting comparison, fixed band thresholds (no per-org overrides or hysteresis). Each would be reasonable in production; neither was needed to meet the requirement.
- **Built as the brief planned:** weekly retraining behind a validation gate, dismiss reasons stored as feedback, and a verify page that recomputes a score from the stored records.
- **Added:** the week-over-week "what changed" explanation, and an alert to the CSM. The brief replaced "email the customer" with drafts, but that alone still relies on the CSM opening the app; the alert closes the VP's "nothing slips" without emailing customers.
- **Found while building:** an annual account can only churn at renewal, so the model uses "renewal inside 90 days", not days to renewal; and a reason is shown only when the value itself is a risk.

## What I deliberately skipped

- **Real integrations.** Sources are landing files written by the generator, read the way webhooks and exports would be. Connectors to Salesforce, Zendesk, Gmail and Stripe are the real work of a production version.
- **Real authentication.** Sign-in is "pick an org and a CSM". It shows the isolation (the session decides what you see), not identity.
- **Emailing customers.** Approving a draft opens it in the CSM's own mail client; the system only ever emails the CSM (an alert), never the customer. A real mail server is configuration, not code: without SMTP, alerts stay in the app.
- **Probability calibration, drift monitoring, per-CSM capacity settings, a manager view.** Useful, not asked for.
- **UI polish.** Plain server-rendered pages.

## What breaks first at 10x

At \~50,000 accounts and \~2 million events:

1. **Feature computation.** Each run loads a tenant's full history into memory and recomputes every feature with pandas (about 1 second for northwind today). At 10× that is slow and memory-hungry; training is worse, because it recomputes features for \~30 historical dates. Fix: compute features incrementally in SQL per account, or keep rolling aggregates updated as events arrive.
2. **SQLite.** One writer at a time, one file on one disk. The web app and the agent share it fine today; with more tenants and more frequent runs, writes queue up. Fix: Postgres, with row-level security on `tenant_id` so isolation is enforced by the database, not only by the app's queries.
3. **One worker, tenants in sequence.** A slow tenant delays everyone else. Fix: a job per tenant on a queue.
4. **Identity rebuilt every run.** The key map is rebuilt in memory from all Salesforce versions each run. Fix: update it incrementally from new Salesforce records.
5. **LLM drafts.** Cost grows with the number of newly red accounts. Fix: a per-run cap and batching.