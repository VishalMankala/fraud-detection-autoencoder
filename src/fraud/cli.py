"""fraud train | fraud monitor | fraud serve"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from fraud.config import Settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fraud")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train, compare, select and save the champion model")
    t.add_argument("--synthetic", action="store_true", help="Use synthetic data (offline demo / CI)")
    t.add_argument("--rows", type=int, default=100_000, help="Synthetic rows")
    t.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for PR-AUC CI")
    t.add_argument("--no-mlflow", action="store_true")

    m = sub.add_parser("monitor", help="PSI drift report for a CSV batch")
    m.add_argument("--batch", required=True, type=Path)
    m.add_argument("--out", type=Path, default=Path("reports/drift.json"))

    s = sub.add_parser("serve", help="Run the FastAPI scoring service")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()

    if args.cmd == "train":
        from fraud import data, train

        if args.synthetic:
            df, source = data.make_synthetic(args.rows, seed=settings.seed), f"synthetic({args.rows})"
        else:
            df, source = data.load(settings.data_path, settings.data_url), settings.data_path.name
        summary = train.run(df, settings, n_boot=args.n_boot, data_source=source,
                            log_mlflow=not args.no_mlflow)
        print((settings.reports_dir / "report.md").read_text())
        print(f"champion={summary['champion']}  model saved to {settings.model_dir}")
    elif args.cmd == "monitor":
        from fraud.bundle import FraudModel
        from fraud.monitor import drift_report, save_report

        model = FraudModel.load(settings.model_dir)
        ref = pd.read_parquet(settings.model_dir / "reference.parquet")
        batch = pd.read_csv(args.batch)
        report = drift_report(ref, batch, model.scores(batch), model.threshold)
        save_report(report, args.out)
        print(json.dumps({k: report[k] for k in ("overall_status", "score_psi", "top_drifted")}, indent=2))
        return 1 if report["overall_status"] == "alert" else 0
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("fraud.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
