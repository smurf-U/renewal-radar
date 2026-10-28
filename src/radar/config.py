"""Runtime configuration. Everything is overridable by environment variable, so the same image runs locally
and deployed.

Each setting below says what it is, how it is used, and where (module: function). Values are read once, when this
module is imported, so a change needs a restart of the worker and the web app.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- Storage ---

    # RADAR_DATA_DIR: folder holding the landing files (see `landing_dir` below).
    # Where: landing_dir; evaluate.write_report (writes docs/EVALUATION.md next to it).
    # In Docker it is the /data volume shared by the init, worker and web containers.
    data_dir: Path = Path(_env("RADAR_DATA_DIR", str(ROOT / "data")))

    # RADAR_DB_PATH: the SQLite database file. All state lives here: raw records, signals, models, scores, drafts,
    # alerts and runs. The worker writes it and the web app reads it.
    # Where: db.connect (opened by the CLI, the worker and every web request).
    db_path: Path = Path(_env("RADAR_DB_PATH", str(ROOT / "data" / "radar.db")))

    # RADAR_SEED: random seed for the synthetic data generator. The same seed gives byte-identical landing files,
    # so results in the README can be reproduced.
    # Where: synth.generate.generate (seeds each org's TenantSimulator).
    seed: int = int(_env("RADAR_SEED", "7"))

    # --- Simulated world ---
    # The generator writes source data up to sim_end; the system clock starts at clock_start and the agent advances
    # it, so "new" data keeps arriving in the live demo exactly as it would from real sources.

    # RADAR_SIM_START: first day of generated history (about three years before clock_start).
    # Where: synth.generate (start of every account's timeline); model.snapshot_dates (the first training snapshot is
    # MIN_HISTORY_DAYS after it, so trend features have history behind them).
    sim_start: date = date.fromisoformat(_env("RADAR_SIM_START", "2023-10-02"))

    # RADAR_SIM_END: last day of generated data. In demo mode the worker stops advancing the clock past it.
    # Where: synth.generate (end of every timeline); worker.next_clock (returns None after it: nothing new to run).
    sim_end: date = date.fromisoformat(_env("RADAR_SIM_END", "2026-12-31"))

    # RADAR_CLOCK_START: the system's "today" on a fresh database. Records that arrive after the clock are not loaded
    # yet; the worker moves the clock forward run by run.
    # Where: pipeline.register_tenants (initial clock of each org); synth.generate (plants the two lost renewals in
    # the quarter before it).
    clock_start: date = date.fromisoformat(_env("RADAR_CLOCK_START", "2026-10-05"))

    # --- Model and ranking ---

    # RADAR_HORIZON_DAYS: the prediction target. The model predicts churn (non-renewal or cancellation) within this
    # many days of the scoring date, and training only uses snapshots whose horizon has ended.
    # Where: model.HORIZON (labels, label_cutoff, the gate's no-leak rule); evaluate (train/test split).
    horizon_days: int = int(_env("RADAR_HORIZON_DAYS", "90"))

    # RADAR_CSM_CAPACITY: how many proactive calls a CSM makes per week, the "k" in "churners in each CSM's top k".
    # It is the metric we optimise and report, not a cap on the worklist.
    # Where: evaluate.evaluate_tenant and write_report (precision at k); model.retrain (the validation gate compares
    # top-k precision of the candidate and the current model).
    csm_capacity: int = int(_env("RADAR_CSM_CAPACITY", "10"))

    # --- Risk bands, on the model's probability of churn within the horizon ---

    # RADAR_RED: probability at or above which an account is red. Turning red triggers a draft and a CSM alert.
    # Where: bands.assign (called by score.score_tenant and evaluate).
    red_threshold: float = float(_env("RADAR_RED", "0.25"))

    # RADAR_YELLOW: probability at or above which an account is yellow (below red). Below it, green.
    # Where: bands.assign. Accounts without recent data are "insufficient" regardless of probability.
    yellow_threshold: float = float(_env("RADAR_YELLOW", "0.10"))

    # --- Agent behaviour ---

    # RADAR_WORKER_INTERVAL_SECONDS: pause between the worker's ticks. Each tick runs every org that has work.
    # Where: worker.run_forever (sleeps this long after each tick).
    worker_interval_seconds: int = int(_env("RADAR_WORKER_INTERVAL_SECONDS", "300"))

    # RADAR_CLOCK_STEP_DAYS: how the clock moves after a successful run. 1 (demo) = one simulated day per tick, so
    # the remaining data plays out in hours; 0 = follow the real calendar, one run per real day. A failed run never
    # moves the clock, so the same day is retried next tick.
    # Where: worker.next_clock.
    clock_step_days: int = int(_env("RADAR_CLOCK_STEP_DAYS", "1"))

    # --- Drafts ---

    # RADAR_ANTHROPIC_MODEL: the Claude model that writes outreach drafts. Used only when ANTHROPIC_API_KEY (or
    # ANTHROPIC_AUTH_TOKEN) is set; otherwise, or on any error or refusal, a template writes the draft.
    # Where: drafts._llm (called by drafts.create_drafts for accounts that newly turned red).
    anthropic_model: str = _env("RADAR_ANTHROPIC_MODEL", "claude-opus-5-5")

    # --- CSM alerts: without an SMTP host, alerts are stored and shown in the app instead of sent ---

    # RADAR_SMTP_HOST: mail server for alert emails to CSMs. Empty = do not send; store the alert with
    # channel='stored' and show it on /notifications.
    # Where: notify.notify_csms (decides send vs store); notify._send (connects).
    smtp_host: str = _env("RADAR_SMTP_HOST", "")

    # RADAR_SMTP_PORT: mail server port. On 587 the connection is upgraded with STARTTLS before logging in.
    # Where: notify._send.
    smtp_port: int = int(_env("RADAR_SMTP_PORT", "587"))

    # RADAR_SMTP_USER: login for the mail server. Empty = send without logging in (e.g. a local relay).
    # Where: notify._send.
    smtp_user: str = _env("RADAR_SMTP_USER", "")

    # RADAR_SMTP_PASSWORD: password for RADAR_SMTP_USER. Only read from the environment, never stored or logged.
    # Where: notify._send.
    smtp_password: str = _env("RADAR_SMTP_PASSWORD", "")

    # RADAR_SMTP_FROM: the From address on alert emails.
    # Where: notify._send.
    smtp_from: str = _env("RADAR_SMTP_FROM", "renewal-radar@localhost")

    # RADAR_BASE_URL: the web app's public address, used to build links in alert emails (account page, drafts).
    # Set it to the hosted URL in a deployment, or the links point at localhost.
    # Where: notify._compose.
    base_url: str = _env("RADAR_BASE_URL", "http://localhost:8000")

    # --- Web app ---

    # RADAR_SESSION_SECRET: key that signs the session cookie holding the signed-in org and CSM. The org always
    # comes from this cookie, so anyone who knows the key could forge another org's session: change it for any
    # public deployment.
    # Where: web.app (SessionMiddleware).
    session_secret: str = _env("RADAR_SESSION_SECRET", "dev-only-secret-change-me")

    # landing_dir (derived, no env var): data_dir/landing. One folder per org with a .jsonl file per source, plus
    # tenants.json (the orgs) and _truth/ (the generator's answer key, read only by evaluate). Stands in for webhook
    # queues and exports.
    # Where: synth.generate (writes it); pipeline.register_tenants (reads tenants.json); ingest.load.ingest_tenant
    # (reads each source file); evaluate.lost_renewals (reads _truth).
    @property
    def landing_dir(self) -> Path:
        return self.data_dir / "landing"


settings = Settings()
