"""Static description of the simulated world: the customer organisations and their data quirks.

Names, job titles and free text (ticket subjects, email bodies) come from Faker in `generate.py`.

The generator is deliberately kept separate from the system. Nothing under `radar.synth` is imported by ingestion,
features, model or web code; the system only ever sees the landing files the generator writes, exactly as it would only
see webhooks and exports from real sources.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TenantSpec:
    id: str
    name: str
    email_domain: str  # domain the tenant's CSMs send email from
    n_accounts: int
    price_per_seat: float
    # Product-wide incidents: ticket volume spikes across every account that week. They are a confounder; a model that
    # treats "tickets went up" as account-specific risk will over-flag during incidents.
    incident_weeks: tuple[str, ...]
    # One week where the product-usage ETL fell behind and every rollup arrived ~10 days late.
    etl_outage_week: str


TENANTS: tuple[TenantSpec, ...] = (
    TenantSpec("northwind", "Northwind Analytics", "northwind.io", 2000, 540.0,
               ("2024-05-13", "2025-11-03"), "2026-08-10"),
    TenantSpec("bluefin", "Bluefin HR", "bluefinhr.com", 1500, 420.0,
               ("2024-09-09", "2026-02-16"), "2025-12-01"),
    TenantSpec("cedar", "Cedar Freight Cloud", "cedarcloud.com", 1000, 610.0,
               ("2025-03-17",), "2026-05-04"),
    TenantSpec("harbor", "Harbor Dental Suite", "harbordental.app", 500, 380.0,
               ("2025-07-21",), "2026-03-09"),
)
