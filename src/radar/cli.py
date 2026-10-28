"""Command line entry point: `radar <command>`."""

from __future__ import annotations

import argparse
import json
import logging

from radar.db import connect, init_db


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="radar")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="write synthetic landing data")
    run = sub.add_parser("run", help="run the pipeline once for every tenant at its current clock")
    run.add_argument("--trigger", choices=("cli", "startup"), default="cli",
                     help="recorded on the run: cli = by hand, startup = by the container on start")
    sub.add_parser("train", help="train a new model for every tenant at its current clock")
    sub.add_parser("evaluate", help="out-of-time evaluation; writes docs/EVALUATION.md")
    sub.add_parser("worker", help="run the unattended agent forever")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "generate":
        from radar.synth.generate import generate
        summary = generate()
        print(json.dumps(summary, indent=1))
        print("total events:", sum(sum(v.values()) for v in summary.values()))
        return

    from radar.pipeline import register_tenants, run_tenant
    conn = connect()
    init_db(conn)
    tenants = register_tenants(conn)
    if args.cmd == "run":
        for tenant_id in tenants:
            out = run_tenant(conn, tenant_id, trigger=args.trigger)
            print(json.dumps({k: out[k] for k in ("tenant", "clock", "status", "error")}
                             | {"score": out["stats"].get("score", {}).get("result"),
                                "drafts": out["stats"].get("drafts", {}).get("result"),
                                "notify": out["stats"].get("notify", {}).get("result")}, default=str))
    elif args.cmd == "train":
        from radar import features, model
        for tenant_id in tenants:
            clock = conn.execute("SELECT clock FROM tenant WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
            print(tenant_id, "model", model.train(conn, tenant_id, features.load(conn, tenant_id), clock))
    elif args.cmd == "evaluate":
        from radar import evaluate
        path = evaluate.write_report(evaluate.run(conn, tenants))
        print("wrote", path)
    elif args.cmd == "worker":
        from radar.worker import run_forever
        run_forever(conn)


if __name__ == "__main__":
    main()
