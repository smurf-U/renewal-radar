"""Makes up about three years of customer data for four companies, as if it came from their five business tools.

The idea in one paragraph
-------------------------
Every customer account has a hidden "health" score that goes up and down week by week. Think of it as how happy the
customer really is. Our system never sees this number, just as a real company can't read its customers' minds. Health
drifts back towards each account's normal level, but events knock it around: the main contact (the champion) leaves,
the customer has a run of serious problems, or they grow and buy more. The five tools each leave clues about that
hidden health, and the clues are blurry, late and incomplete:

* product    usage numbers every 4 weeks: unhappy customers use the product less (only some accounts send usage)
* zendesk    support tickets: unhappy customers file more and angrier tickets; a product outage makes everyone file some
* gmail      emails between the CSM and the customer: unhappy customers reply less; email to someone who left bounces
* stripe     invoices: unhappy customers' payments fail more often, and a card that keeps failing can end the contract
* salesforce the account, its contacts and its renewal deals; a renewal marked "lost" is how we know a customer left

Whether a customer leaves (churns) depends on their health: annual customers decide at renewal, based on how they felt
in the weeks before it; monthly customers can leave any week, more likely when unhappy. A few leave for reasons that
have nothing to do with health, such as being bought by another company or closing down.

How the data is made messy on purpose
-------------------------------------
Real data is never clean, so the generator copies the usual problems:
- records arrive late (sometimes very late), out of order, or twice
- some usage numbers are corrected and sent again later
- some lines are broken, and dates come in different formats and time zones
- each tool identifies the customer differently (Salesforce id, website, email, Stripe id, workspace id), and some of
  those ids are missing or only filled in months later
- some tickets come from personal emails (like gmail.com) that can't be linked to any company
- the same company sometimes exists twice in Salesforce, and there are internal test accounts
- history before the company started using these tools is cut off, and some accounts leave almost no trace at all

What it writes
--------------
data/landing/<company>/<tool>.jsonl: one record per line as {"arrived_at", "body"}, in the order they arrived.
data/landing/_truth/<company>.json: the answer key (who really left and why). Only the evaluation reads it, to check
the results; the system itself never does.

Names of companies and people, job titles, ticket subjects and email text come from the Faker library. That text is
filler: no part of the model reads it. The churn clues are only in what the system measures (how many tickets and how
urgent, replies, bounces, payments, usage).
"""

from __future__ import annotations

import json
import math
import random
import re
import string
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import numpy as np
from faker import Faker

from radar.config import settings
from radar.synth import world
from radar.synth.world import TenantSpec

UTC = timezone.utc
CUSTOMER_TZS = (-8, -7, -6, -5, -5, -5, 0, 1, 5.5)
USAGE_PERIOD_WEEKS = 4


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def week_floor(d: date) -> date:
    return d - timedelta(days=d.weekday())


@dataclass
class Contact:
    id: str
    email: str
    title: str
    champion: bool
    active: bool = True


@dataclass
class Account:
    id: str
    name: str
    domain: str
    alias_domain: str | None
    workspace_id: str | None
    stripe_id: str
    stripe_id_known_from: date | None  # None = in SFDC from the start; otherwise filled in later
    segment: str
    seats: int
    arr: float
    plan: str  # annual | monthly
    start: date
    csm_email: str
    tz_hours: float
    uses_zendesk: bool
    email_intensity: float
    mu: float
    health: float
    contacts: list[Contact] = field(default_factory=list)
    churned_on: date | None = None
    churn_reason: str | None = None
    is_test: bool = False
    duplicate_of: str | None = None
    scenario: str | None = None
    scenario_renewal: date | None = None  # the one renewal the scenario loses


class Emitter:
    """Collects source records with an arrival time computed from per-source lag behaviour."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.records: dict[str, list[tuple[datetime, dict]]] = {
            s: [] for s in ("salesforce", "zendesk", "gmail", "product", "stripe")
        }

    def _lag(self, source: str) -> timedelta:
        r = self.rng
        if r.random() < 0.004:  # occasional backfill / replay that lands weeks later
            return timedelta(days=r.uniform(15, 60))
        if source == "salesforce":
            return timedelta(minutes=r.expovariate(1 / 20))
        if source == "zendesk":
            return timedelta(hours=r.uniform(1, 9)) if r.random() < 0.02 else timedelta(seconds=r.expovariate(1 / 30))
        if source == "gmail":
            return timedelta(minutes=r.uniform(0, 60))
        if source == "stripe":
            return timedelta(seconds=r.expovariate(1 / 5))
        return timedelta(hours=r.uniform(20, 48))

    def emit(self, source: str, occurred: datetime, body: dict, lag: timedelta | None = None,
             dup_rate: float = 0.0) -> None:
        arrived = occurred + (lag if lag is not None else self._lag(source))
        self.records[source].append((arrived, body))
        if dup_rate and self.rng.random() < dup_rate:  # at-least-once delivery: same record, later
            self.records[source].append((arrived + timedelta(minutes=self.rng.uniform(5, 2880)), body))


def _id(rng: random.Random, prefix: str, n: int, alphabet: str = string.ascii_letters + string.digits) -> str:
    return prefix + "".join(rng.choice(alphabet) for _ in range(n))


def _sfdc_ts(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000+0000")


def _z_ts(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _at(d: date, rng: random.Random, business_hours: bool = True) -> datetime:
    hour = rng.uniform(13, 23) if business_hours else rng.uniform(0, 24)  # ~US business hours in UTC
    return datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(hours=hour)


class TenantSimulator:
    def __init__(self, spec: TenantSpec, seed: int):
        self.spec = spec
        self.rng = random.Random(f"{seed}:{spec.id}")
        self.np = np.random.default_rng(zlib.crc32(f"{seed}:{spec.id}".encode()))
        self.out = Emitter(self.rng)
        self.start = settings.sim_start
        self.end = settings.sim_end
        self.migration = datetime(self.start.year, self.start.month, self.start.day, 6, tzinfo=UTC)
        self.accounts: list[Account] = []
        self.csms: list[str] = []
        self.incidents = {date.fromisoformat(w) for w in spec.incident_weeks}
        self.etl_outage = date.fromisoformat(spec.etl_outage_week)
        # The simulation steps week by week from Mondays; any other day would silently never match.
        bad = [d for d in (*self.incidents, self.etl_outage) if d.weekday() != 0]
        if bad:
            raise ValueError(f"{spec.id}: incident/outage weeks must be Mondays, got {bad}")
        # Names, job titles and free text come from Faker, seeded per tenant so the output is reproducible (and pinned
        # to one Faker version in pyproject, since its word lists change between releases).
        self.fake = Faker("en_US")
        self.fake.seed_instance(f"{seed}:{spec.id}")
        self._names: set[str] = set()

    # ----------------------------------------------------------------------------------------------- accounts
    def _company(self) -> tuple[str, str]:
        while True:
            name = self.fake.company()
            # Website from the first two words of the name: "Robinson-Grimes" -> robinsongrimes.com.
            words = [w for w in re.split(r"[^a-z]+", name.lower()) if w and w != "and"]
            base = "".join(words[:2])
            if base not in self._names:
                self._names.add(base)
                return name, f"{base}.{self.fake.tld()}"

    def _person_email(self, domain: str) -> tuple[str, str]:
        r = self.rng
        first, last = self.fake.first_name(), self.fake.last_name()
        fmt = r.choice(("{f}.{l}", "{f}{l}", "{fi}{l}", "{f}"))
        local = fmt.format(f=first.lower(), l=last.lower(), fi=first[0].lower())
        return f"{first} {last}", f"{local}@{domain}"

    def build_accounts(self) -> None:
        r, spec = self.rng, self.spec
        # ~70% of accounts are live at any time; size the team for ~120 accounts per CSM.
        n_csms = max(2, round(spec.n_accounts * 0.7 / 120))
        self.csms = [self._person_email(spec.email_domain)[1] for _ in range(n_csms)]
        history_days = (self.end - self.start).days
        for i in range(spec.n_accounts):
            name, domain = self._company()
            seg = r.choices(("SMB", "MM", "ENT"), (0.6, 0.3, 0.1))[0]
            seats = int({"SMB": r.lognormvariate(2.6, 0.5), "MM": r.lognormvariate(4.6, 0.5),
                         "ENT": r.lognormvariate(6.4, 0.6)}[seg]) + 3
            discount = {"SMB": 1.0, "MM": 0.85, "ENT": 0.7}[seg]
            arr = round(seats * spec.price_per_seat * discount * r.uniform(0.85, 1.15), -1)
            plan = "monthly" if seg == "SMB" and r.random() < 0.3 else "annual"
            if r.random() < 0.38:  # existing customers at the time of the system migration
                start = self.start - timedelta(days=r.randint(30, 4 * 365))
            else:
                start = self.start + timedelta(days=r.randint(0, history_days - 60))
            low_touch = r.random() < 0.08  # accounts that leave almost no trace anywhere
            mu = r.gauss(0.9, 0.75)
            acct = Account(
                id="001" + _id(r, "", 15, string.ascii_uppercase + string.digits),
                name=name, domain=domain,
                alias_domain=(f"{domain.split('.')[0]}-group.com" if r.random() < 0.06 else None),
                workspace_id=(None if low_touch or r.random() < 0.45 else _id(r, "ws_", 12, "0123456789abcdef")),
                stripe_id=_id(r, "cus_", 14),
                stripe_id_known_from=(start + timedelta(days=r.randint(20, 200)) if r.random() < 0.05 else None),
                segment=seg, seats=seats, arr=arr, plan=plan, start=start,
                csm_email=r.choice(self.csms),
                tz_hours=r.choice(CUSTOMER_TZS),
                uses_zendesk=not low_touch and r.random() < 0.8,
                email_intensity=0.15 if low_touch else {"SMB": 0.6, "MM": 1.0, "ENT": 1.6}[seg],
                mu=mu, health=r.gauss(mu, 0.4),
            )
            for j in range(r.randint(1, 4) if not low_touch else 1):
                full, email = self._person_email(domain)
                acct.contacts.append(Contact(_id(r, "003", 15, string.ascii_uppercase + string.digits), email,
                                             self.fake.job(), champion=(j == 0)))
            self.accounts.append(acct)

        # Duplicate SFDC records for the same company (different Id, same website, slightly different name).
        for src in r.sample(self.accounts, k=max(3, spec.n_accounts // 100)):
            dup = Account(**{**src.__dict__, "contacts": [],
                             "id": "001" + _id(r, "", 15, string.ascii_uppercase + string.digits),
                             "name": src.name.replace(" Inc", ", Inc.").replace(" LLC", ", L.L.C.") + " ",
                             "duplicate_of": src.id, "workspace_id": None, "uses_zendesk": False,
                             "email_intensity": 0.0})
            self.accounts.append(dup)
        # Internal test accounts that must never appear on a CSM's list.
        for k in range(3):
            self.accounts.append(Account(
                id="001" + _id(r, "", 15, string.ascii_uppercase + string.digits),
                name=f"TEST ACCOUNT {k + 1} - DO NOT USE", domain=self.spec.email_domain, alias_domain=None,
                workspace_id=_id(r, "ws_", 12, "0123456789abcdef"), stripe_id=_id(r, "cus_", 14),
                stripe_id_known_from=None, segment="SMB", seats=5, arr=0.0, plan="annual",
                start=self.start - timedelta(days=400), csm_email=self.csms[0], tz_hours=0, uses_zendesk=True,
                email_intensity=0.2, mu=0.5, health=0.5, is_test=True,
                contacts=[Contact(_id(r, "003", 15), f"qa{k}@{self.spec.email_domain}", "QA", True)]))

    def plant_lost_renewal_scenarios(self) -> None:
        """The VP's 'two renewals nobody saw coming': annual accounts renewing in the quarter before the clock starts,
        whose signals were sitting in Zendesk and usage for months. Recorded in the truth file for the backtest."""
        if self.spec.id != "northwind":
            return
        q_start = settings.clock_start - timedelta(days=95)
        candidates = [a for a in self.accounts
                      if a.plan == "annual" and a.segment in ("MM", "ENT") and a.workspace_id and a.uses_zendesk
                      and not a.duplicate_of and not a.is_test and a.start < q_start - timedelta(days=500)
                      and q_start <= self._next_renewal(a, q_start) < settings.clock_start - timedelta(days=10)]
        for a in candidates[:2]:
            a.scenario = "lost_renewal"
            a.scenario_renewal = self._next_renewal(a, q_start)
            a.mu, a.health = 1.4, 1.4

    # ---------------------------------------------------------------------------------------------- helpers
    @staticmethod
    def _next_renewal(a: Account, on_or_after: date) -> date:
        years = max(0, on_or_after.year - a.start.year - 1)
        d = a.start.replace(year=a.start.year + years) if not (a.start.month == 2 and a.start.day == 29) \
            else date(a.start.year + years, 2, 28)
        while d < on_or_after:
            years += 1
            d = date(a.start.year + years, a.start.month, min(a.start.day, 28))
        return d

    def _sfdc_account(self, a: Account, when: datetime, status: str = "Active", stripe_known: bool = True) -> None:
        r = self.rng
        website = r.choice((a.domain, f"https://www.{a.domain}/", f"http://{a.domain}", f"www.{a.domain}"))
        arr: object = a.arr
        if r.random() < 0.1:
            arr = f"${a.arr:,.2f}"  # currency-formatted text from a legacy import
        body = {
            "attributes": {"type": "Account"}, "Id": a.id, "Name": a.name, "Website": website,
            "Alias_Domains__c": a.alias_domain, "Stripe_Customer_Id__c": a.stripe_id if stripe_known else None,
            "Workspace_Id__c": a.workspace_id, "Owner_Email__c": a.csm_email, "Segment__c": a.segment,
            "Seats__c": a.seats, "ARR__c": arr, "Plan__c": a.plan, "Status__c": status,
            "Customer_Since__c": a.start.isoformat(), "Is_Test__c": a.is_test or None,
            "CreatedDate": _sfdc_ts(datetime(a.start.year, a.start.month, a.start.day, 15, tzinfo=UTC)),
            "LastModifiedDate": _sfdc_ts(when),
        }
        self.out.emit("salesforce", when, body)

    def _sfdc_contact(self, a: Account, c: Contact, when: datetime, lag: timedelta | None = None) -> None:
        body = {"attributes": {"type": "Contact"}, "Id": c.id, "AccountId": a.id, "Email": c.email,
                "Title": c.title, "Is_Champion__c": c.champion, "Inactive__c": not c.active,
                "LastModifiedDate": _sfdc_ts(when)}
        self.out.emit("salesforce", when, body, lag=lag)

    def _sfdc_opp(self, a: Account, opp_id: str, stage: str, close: date, amount: float, when: datetime,
                  lag: timedelta | None = None, loss_reason: str | None = None) -> None:
        body = {"attributes": {"type": "Opportunity"}, "Id": opp_id, "AccountId": a.id, "Type": "Renewal",
                "StageName": stage, "CloseDate": close.isoformat(), "Amount": amount,
                "IsClosed": stage.startswith("Closed"), "IsWon": stage == "Closed Won",
                "Loss_Reason__c": loss_reason, "LastModifiedDate": _sfdc_ts(when)}
        self.out.emit("salesforce", when, body, lag=lag)

    def _gmail(self, a: Account, when: datetime, frm: str, to: str, subject: str, snippet: str, thread: str,
               extra_headers: list[dict] | None = None) -> None:
        r = self.rng
        inbound = not frm.endswith("@" + self.spec.email_domain)
        tzh = a.tz_hours if inbound else -5
        local = when.astimezone(timezone(timedelta(hours=tzh)))
        # Sender clocks are not always right; the Date header can drift. internalDate is server receipt time.
        if inbound and r.random() < 0.03:
            local = local + timedelta(minutes=r.uniform(-240, 240))
        headers = [{"name": "From", "value": frm}, {"name": "To", "value": to},
                   {"name": "Subject", "value": subject}, {"name": "Date", "value": format_datetime(local)}]
        body = {"id": _id(r, "", 16, "0123456789abcdef"), "threadId": thread,
                "labelIds": ["INBOX"] if inbound else ["SENT"], "snippet": snippet,
                "internalDate": str(int(when.timestamp() * 1000)),
                "payload": {"headers": headers + (extra_headers or [])}}
        self.out.emit("gmail", when, body)

    def _stripe(self, a: Account, when: datetime, etype: str, obj: dict) -> None:
        body = {"id": _id(self.rng, "evt_", 24), "object": "event", "type": etype, "created": int(when.timestamp()),
                "data": {"object": {**obj, "customer": a.stripe_id}}}
        self.out.emit("stripe", when, body, dup_rate=0.03)

    def _invoice(self, a: Account, d: date, amount: float, health: float, monthly: bool) -> int:
        """Returns number of consecutive failures (monthly plans churn involuntarily after 3)."""
        r = self.rng
        when = _at(d, r, business_hours=False)
        inv = _id(r, "in_", 20)
        cents = int(round(amount * 100))
        p_fail = 0.015 + 0.14 * sigmoid(-2.0 * health - 0.6)
        failures = 0
        for attempt in range(3):
            if r.random() < p_fail:
                failures += 1
                self._stripe(a, when, "invoice.payment_failed",
                             {"id": inv, "object": "invoice", "amount_due": cents, "attempt_count": attempt + 1,
                              "billing_reason": "subscription_cycle"})
                when += timedelta(days=r.uniform(2, 6))
                p_fail = 0.35 if monthly and health < -0.5 else 0.2
            else:
                self._stripe(a, when, "invoice.paid",
                             {"id": inv, "object": "invoice", "amount_paid": cents, "attempt_count": attempt + 1})
                return 0
        return failures

    # ------------------------------------------------------------------------------------------- simulation
    def simulate(self) -> None:
        for a in self.accounts:
            self._simulate_account(a)

    def _simulate_account(self, a: Account) -> None:
        r = self.rng
        first = max(a.start, self.start)
        # Initial SFDC state: legacy accounts arrive in the migration bulk load, new ones when created.
        created = self.migration if a.start < self.start else _at(a.start, r)
        self._sfdc_account(a, created, stripe_known=a.stripe_id_known_from is None)
        for c in a.contacts:
            self._sfdc_contact(a, c, created + timedelta(minutes=r.uniform(1, 120)))
        if a.duplicate_of:
            return

        weeks_hist: list[float] = []
        thread_seq = 0
        esc_left = 0
        pending_contact_update: list[tuple[date, Contact]] = []
        opp_id: str | None = None
        opp_renewal: date | None = None
        stripe_filled = a.stripe_id_known_from is None
        monthly_next = first + timedelta(days=r.randint(0, 27))
        if a.start >= self.start and a.plan == "annual":
            self._invoice(a, a.start, a.arr, a.health, monthly=False)

        wk = week_floor(first)
        while wk <= self.end:
            today = max(wk, first)
            # --- latent health dynamics
            shock = 0.0
            if not a.is_test:
                if r.random() < 0.0035 and any(c.champion and c.active for c in a.contacts):
                    champ = next(c for c in a.contacts if c.champion and c.active)
                    champ.active = False
                    a.mu -= 0.9
                    shock -= 0.6
                    pending_contact_update.append((today + timedelta(days=r.randint(3, 45)), champ))
                if esc_left == 0 and r.random() < 0.005:
                    esc_left = r.randint(3, 7)
                if r.random() < 0.003:
                    a.mu += 0.6
                if a.scenario_renewal:
                    left = (a.scenario_renewal - today).days
                    if 0 < left <= 120:
                        a.mu = -1.6  # the slide nobody noticed: escalations, usage decay, champion gone
                        if left <= 100 and esc_left == 0:
                            esc_left = 6
                        if left <= 90 and any(c.champion and c.active for c in a.contacts):
                            champ = next(c for c in a.contacts if c.champion and c.active)
                            champ.active = False
                            pending_contact_update.append((today + timedelta(days=40), champ))
            if esc_left:
                shock -= 0.25
            a.health += 0.06 * (a.mu - a.health) + r.gauss(0, 0.13) + shock
            h = a.health
            weeks_hist.append(h)
            incident = wk in self.incidents

            # --- salesforce: delayed contact deactivation, stripe id fill-in, renewal pipeline
            for due, c in [p for p in pending_contact_update if p[0] <= today]:
                pending_contact_update.remove((due, c))
                self._sfdc_contact(a, c, _at(due, r))
                if r.random() < 0.5:
                    _, email = self._person_email(a.domain)
                    nc = Contact(_id(r, "003", 15, string.ascii_uppercase + string.digits), email,
                                 self.fake.job(), champion=True)
                    a.contacts.append(nc)
                    self._sfdc_contact(a, nc, _at(due + timedelta(days=r.randint(5, 40)), r))
            if not stripe_filled and a.stripe_id_known_from and today >= a.stripe_id_known_from:
                stripe_filled = True
                self._sfdc_account(a, _at(today, r), stripe_known=True)

            churn_now = False
            if a.plan == "annual":
                renewal = self._next_renewal(a, today)
                days_to = (renewal - today).days
                if opp_id is None and days_to <= 120 and renewal > a.start:
                    opp_id, opp_renewal = _id(r, "006", 15, string.ascii_uppercase + string.digits), renewal
                    self._sfdc_opp(a, opp_id, "Prospecting", renewal, a.arr, _at(today, r))
                if opp_id and opp_renewal and 0 <= (opp_renewal - today).days < 7:
                    window = weeks_hist[-10:]
                    p_churn = sigmoid(-2.2 - 1.7 * (sum(window) / len(window) - 0.4))
                    unrelated = r.random() < 0.012
                    if opp_renewal == a.scenario_renewal:
                        p_churn = 1.0
                    entered = timedelta(days=r.uniform(1, 21)) if r.random() < 0.15 else None
                    if unrelated or r.random() < p_churn:
                        reason = r.choice(("Acquired", "Out of business")) if unrelated else r.choice(
                            ("Price", "Low adoption", "Competitor", "Product gaps", "Budget cuts"))
                        self._sfdc_opp(a, opp_id, "Closed Lost", opp_renewal, a.arr, _at(opp_renewal, r),
                                       lag=entered, loss_reason=reason)
                        a.churned_on, a.churn_reason, churn_now = opp_renewal, reason, True
                    else:
                        close = opp_renewal + timedelta(days=r.randint(0, 25) if r.random() < 0.3 else 0)
                        if h < -0.3 and r.random() < 0.3:  # contraction at renewal
                            old_seats = a.seats
                            a.seats = max(3, int(a.seats * r.uniform(0.5, 0.85)))
                            a.arr = round(a.arr * a.seats / old_seats, -1)
                        self._sfdc_opp(a, opp_id, "Closed Won", close, a.arr, _at(close, r), lag=entered)
                        self._invoice(a, close, a.arr, h, monthly=False)
                        self._sfdc_account(a, _at(close, r) + timedelta(hours=1))
                    opp_id = opp_renewal = None
            else:
                if r.random() < sigmoid(-6.0 - 1.5 * (h - 0.4)) or r.random() < 0.0004:
                    a.churned_on, a.churn_reason, churn_now = today, "Cancelled (self-serve)", True
                while not churn_now and monthly_next < wk + timedelta(days=7):
                    if monthly_next >= first:
                        fails = self._invoice(a, monthly_next, round(a.arr / 12, 2), h, monthly=True)
                        if fails >= 3:
                            a.churned_on, a.churn_reason, churn_now = monthly_next, "Involuntary (payment)", True
                    monthly_next += timedelta(days=30)

            if churn_now:
                when = _at(a.churned_on, r)
                self._stripe(a, when, "customer.subscription.deleted",
                             {"id": _id(r, "sub_", 20), "object": "subscription", "status": "canceled",
                              "cancellation_details": {"reason": "cancellation_requested"}})
                self._sfdc_account(a, when + timedelta(days=r.uniform(0, 14)), status="Churned")
                # a trickle of trailing activity after churn is normal (exports, a last ticket, an angry email)
                if a.uses_zendesk and r.random() < 0.3:
                    self._ticket(a, a.churned_on + timedelta(days=r.randint(1, 10)), h, "account")
                return

            # --- product usage (4-weekly rollup)
            if a.workspace_id and wk.toordinal() // 7 % USAGE_PERIOD_WEEKS == 0 and r.random() > 0.02:
                self._usage(a, wk, h)

            # --- zendesk
            if a.uses_zendesk:
                base = 0.010 * (a.seats ** 0.35)
                lam = base * (0.5 + 2.2 * sigmoid(-1.6 * h)) * (4.0 if incident else 1.0)
                if esc_left:
                    lam += 0.35
                for _ in range(self.np.poisson(lam)):
                    kind = "escalation" if (esc_left and r.random() < 0.5) else r.choices(
                        ("how_to", "bug", "billing", "account"), (0.45, 0.3, 0.1, 0.15))[0]
                    self._ticket(a, today + timedelta(days=r.randint(0, 6)), h, kind, incident=incident)

            # --- gmail
            p_out = 0.035 * a.email_intensity * (1.6 if a.plan == "annual" and opp_id else 1.0)
            if r.random() < p_out and a.contacts:
                thread_seq += 1
                thread = f"{a.id[-6:]}{thread_seq:05d}"
                active = [c for c in a.contacts if c.active]
                target = r.choice(active or a.contacts)
                if not active and r.random() < 0.5:
                    target = a.contacts[0]
                sent = _at(today + timedelta(days=r.randint(0, 4)), r)
                subj = self.fake.sentence(nb_words=4).rstrip(".")
                self._gmail(a, sent, a.csm_email, target.email, subj, "Hi - wanted to check in on how things are "
                            "going and whether there's anything we can help with.", thread)
                if not target.active:
                    self._gmail(a, sent + timedelta(minutes=r.uniform(1, 5)), "mailer-daemon@googlemail.com",
                                a.csm_email, "Delivery Status Notification (Failure)",
                                f"Address not found. Your message wasn't delivered to {target.email} because the "
                                "address couldn't be found.", thread,
                                extra_headers=[{"name": "X-Failed-Recipients", "value": target.email}])
                elif r.random() < sigmoid(1.1 * h + 0.4):
                    delay = timedelta(hours=r.lognormvariate(2.5 - 0.6 * min(h, 1.5), 0.8))
                    self._gmail(a, sent + delay, target.email, a.csm_email, "Re: " + subj,
                                self._snippet(), thread)
            if a.contacts and r.random() < 0.012 * a.email_intensity + (0.2 if esc_left else 0):
                thread_seq += 1
                c = r.choice([c for c in a.contacts if c.active] or a.contacts)
                frm = c.email
                if r.random() <= 0.08 and a.alias_domain:  # draw first: keeps the random stream (and data) unchanged
                    frm = c.email.split("@")[0] + "@" + a.alias_domain
                self._gmail(a, _at(today + timedelta(days=r.randint(0, 6)), r), frm, a.csm_email,
                            r.choice(("Question", "Issue with our account", "Quick one", "Feedback",
                                      "Urgent: problem")), self._snippet(),
                            f"{a.id[-6:]}{thread_seq:05d}")

            if esc_left:
                esc_left -= 1
            wk += timedelta(days=7)

    def _snippet(self) -> str:
        return self.fake.paragraph(nb_sentences=2)

    def _usage(self, a: Account, wk: date, h: float) -> None:
        r = self.rng
        period_end = wk + timedelta(weeks=USAGE_PERIOD_WEEKS)
        season = 0.7 if (wk.month == 12 and wk.day >= 18) or (wk.month == 1 and wk.day <= 2) else 1.0
        util = sigmoid(1.4 * h - 0.2 + r.gauss(0, 0.25)) * season
        wau = max(0, int(round(a.seats * util)))
        core = int(wau * r.lognormvariate(3.0, 0.3))
        generated = datetime(period_end.year, period_end.month, period_end.day, 2, tzinfo=UTC)
        lag = timedelta(hours=r.uniform(4, 40))
        if week_floor(period_end) == self.etl_outage or wk == self.etl_outage:
            lag += timedelta(days=10)
        body = {"workspace_id": a.workspace_id, "week_start": wk.isoformat(), "period_days": USAGE_PERIOD_WEEKS * 7,
                "wau": wau, "events": core, "seats_active": min(a.seats, wau + r.randint(0, 3)),
                "generated_at": generated.isoformat()}
        self.out.emit("product", generated, body, lag=lag)
        if r.random() < 0.01:  # a restated rollup: same period, corrected numbers, generated later
            fix = {**body, "wau": int(wau * r.uniform(0.9, 1.1)),
                   "generated_at": (generated + timedelta(days=3)).isoformat()}
            self.out.emit("product", generated + timedelta(days=3), fix, lag=timedelta(hours=2))

    def _ticket(self, a: Account, d: date, h: float, kind: str, incident: bool = False) -> None:
        r = self.rng
        created = _at(d, r)
        tid = r.randint(10_000, 9_999_999)
        if kind == "escalation":
            priority = r.choice(("urgent", "high"))
        else:
            priority = "urgent" if r.random() < 0.03 + 0.12 * sigmoid(-2 * h) else r.choices(
                ("low", "normal", "high", None), (0.25, 0.5, 0.15, 0.1))[0]
        contact = r.choice(a.contacts) if a.contacts else None
        if contact is None or r.random() < 0.06:
            requester = self.fake.free_email()  # personal address: unresolvable
        elif a.alias_domain and r.random() < 0.15:
            requester = contact.email.split("@")[0] + "@" + a.alias_domain
        else:
            requester = contact.email
        tags = [kind] + (["incident"] if incident else [])
        subject = self.fake.sentence(nb_words=6).rstrip(".")
        if incident and r.random() < 0.7:
            subject, tags = "Is the app down? Seeing errors everywhere", tags + ["outage"]
        ticket = {"id": tid, "subject": subject, "priority": priority, "status": "new",
                  "requester": {"email": requester}, "tags": tags, "via": {"channel": r.choice(("email", "web"))}}

        def ev(t: datetime, etype: str, **changes) -> None:
            self.out.emit("zendesk", t, {"id": r.randint(10**9, 10**10), "type": etype, "created_at": _z_ts(t),
                                         "ticket": {**ticket, **changes}}, dup_rate=0.02)

        ev(created, "ticket.created")
        if r.random() < 0.9:
            solved = created + timedelta(hours=r.lognormvariate(3.2 if priority != "urgent" else 2.2, 1.0))
            ev(solved, "ticket.solved", status="solved")
            if r.random() < 0.3:
                bad = r.random() < sigmoid(-1.6 * h - 0.8) or kind == "escalation" and r.random() < 0.6
                ev(solved + timedelta(hours=r.uniform(1, 72)), "ticket.satisfaction_rated", status="solved",
                   satisfaction_rating={"score": "bad" if bad else "good"})

    # ------------------------------------------------------------------------------------------------ output
    def write(self, root: Path) -> dict:
        tdir = root / self.spec.id
        tdir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for source, recs in self.out.records.items():
            recs.sort(key=lambda x: x[0])
            with open(tdir / f"{source}.jsonl", "w") as f:
                for arrived, body in recs:
                    line = json.dumps({"arrived_at": _z_ts(arrived), "body": body}, separators=(",", ":"))
                    if self.rng.random() < 0.0005:
                        line = line[: len(line) // 2]  # truncated write
                    f.write(line + "\n")
            counts[source] = len(recs)
        truth = {
            "tenant": self.spec.id,
            "csms": self.csms,
            "accounts": [{"id": a.id, "name": a.name, "segment": a.segment, "plan": a.plan,
                          "start": a.start.isoformat(),
                          "churned_on": a.churned_on.isoformat() if a.churned_on else None,
                          "churn_reason": a.churn_reason, "is_test": a.is_test, "duplicate_of": a.duplicate_of,
                          "scenario": a.scenario, "has_telemetry": bool(a.workspace_id),
                          "uses_zendesk": a.uses_zendesk} for a in self.accounts],
        }
        (root / "_truth").mkdir(exist_ok=True)
        (root / "_truth" / f"{self.spec.id}.json").write_text(json.dumps(truth, indent=1))
        return counts


def generate(out_dir: Path | None = None, seed: int | None = None) -> dict[str, dict[str, int]]:
    root = out_dir or settings.landing_dir
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in world.TENANTS:
        sim = TenantSimulator(spec, settings.seed if seed is None else seed)
        sim.build_accounts()
        sim.plant_lost_renewal_scenarios()
        sim.simulate()
        summary[spec.id] = sim.write(root)
    tenants = {"tenants": [{"id": t.id, "name": t.name, "email_domain": t.email_domain} for t in world.TENANTS]}
    (root / "tenants.json").write_text(json.dumps(tenants, indent=1))
    return summary
