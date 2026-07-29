"""Orchestrator CLI for the NSE ML trading pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running as `python main.py` from trading_ml/
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import settings  # noqa: E402


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_download(args: argparse.Namespace) -> None:
    from src.download import download_all

    stats = download_all(force=args.force)
    print(stats)


def cmd_features(args: argparse.Namespace) -> None:
    from src.features import build_all_features

    n = build_all_features(force=args.force)
    print(f"features written: {n}")


def cmd_targets(args: argparse.Namespace) -> None:
    from src.targets import attach_targets_to_features

    n = attach_targets_to_features(force=args.force)
    print(f"targets attached: {n}")


def cmd_master(_args: argparse.Namespace) -> None:
    from src.utils import build_master

    master = build_master()
    print(f"master rows={len(master)} cols={len(master.columns)} path={settings.MASTER_PARQUET}")


def cmd_train(args: argparse.Namespace) -> None:
    from src.train import run_walk_forward

    results = run_walk_forward()
    done = sum(1 for r in results if not r.get("skipped"))
    print(f"trained folds: {done}/{len(results)}")


def cmd_holdout(args: argparse.Namespace) -> None:
    """Train to knowledge cutoff, evaluate next 6 months with no label leakage."""
    from src.train import run_holdout

    result = run_holdout(
        as_of=args.as_of,
        test_start=args.test_start,
        test_end=args.test_end,
        run_bt=not args.no_backtest,
    )
    print("train meta:", result["train"]["meta"])
    print("test IC:", result["test_ic"])
    if result["backtest"]:
        print("backtest:", result["backtest"])


def cmd_retrain(args: argparse.Namespace) -> None:
    """
    Continuous training: fit a new model using only labels known by --as-of.
    Schedule monthly/weekly: python main.py retrain --as-of YYYY-MM-DD
    """
    import pandas as pd
    from src.train import train_as_of

    as_of = args.as_of or str(pd.Timestamp.today().normalize().date())
    result = train_as_of(as_of)
    print(result["meta"])


def cmd_predict(args: argparse.Namespace) -> None:
    from src.predict import predict_date, predict_range
    from src.train import load_master

    master = load_master()
    if args.start and args.end:
        out = predict_range(args.start, args.end, master_df=master, save=True)
        print(out.groupby("date").head(5))
    else:
        date = args.date or str(master["date"].max().date())
        out = predict_date(date, master_df=master)
        settings.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(settings.PREDICTIONS_DIR / f"preds_{date}.csv", index=False)
        print(out.head(args.top))


def cmd_backtest(args: argparse.Namespace) -> None:
    from src.backtest import run_backtest

    result = run_backtest(
        start=args.start,
        end=args.end,
        top_n=args.top,
        exit_mode=args.exit_mode,
    )
    print(result["metrics"])


def cmd_all(args: argparse.Namespace) -> None:
    import pandas as pd

    cmd_download(args)
    cmd_features(args)
    cmd_targets(args)
    cmd_master(args)
    cmd_train(args)
    # predict latest + backtest last few years if data allows
    from src.train import load_master

    master = load_master()
    end = str(master["date"].max().date())
    start = str((master["date"].max() - pd.DateOffset(years=3)).date())
    args.start, args.end, args.date, args.top = start, end, None, settings.TOP_N
    cmd_predict(args)
    cmd_backtest(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NSE ML Trading Pipeline")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="Download Yahoo OHLCV")
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=cmd_download)

    f = sub.add_parser("features", help="Build feature parquets")
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=cmd_features)

    t = sub.add_parser("targets", help="Attach forward targets")
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=cmd_targets)

    m = sub.add_parser("master", help="Build master panel")
    m.set_defaults(func=cmd_master)

    tr = sub.add_parser("train", help="Walk-forward train LGBM+RF")
    tr.set_defaults(func=cmd_train)

    ho = sub.add_parser(
        "holdout",
        help="Leakage-safe holdout: train to as-of, test next window (default Jan29→Jul29 2026)",
    )
    ho.add_argument("--as-of", default=None, help="Knowledge cutoff (default settings.HOLDOUT_AS_OF)")
    ho.add_argument("--test-start", default=None)
    ho.add_argument("--test-end", default=None)
    ho.add_argument("--no-backtest", action="store_true")
    ho.set_defaults(func=cmd_holdout)

    rt = sub.add_parser(
        "retrain",
        help="Train production model as-of a date (labels fully known by that date only)",
    )
    rt.add_argument(
        "--as-of",
        default=None,
        help="Knowledge cutoff YYYY-MM-DD (default: today). Enforces 21d label purge.",
    )
    rt.set_defaults(func=cmd_retrain)

    pr = sub.add_parser("predict", help="Rank stocks for a date or range")
    pr.add_argument("--date", default=None)
    pr.add_argument("--start", default=None)
    pr.add_argument("--end", default=None)
    pr.add_argument("--top", type=int, default=20)
    pr.set_defaults(func=cmd_predict)

    bt = sub.add_parser("backtest", help="Weekly top-N backtest")
    bt.add_argument("--start", default=None)
    bt.add_argument("--end", default=None)
    bt.add_argument("--top", type=int, default=None)
    bt.add_argument(
        "--exit-mode",
        choices=["rank_atr", "fixed_hold"],
        default=None,
        help="rank_atr (default) or fixed_hold baseline",
    )
    bt.set_defaults(func=cmd_backtest)

    a = sub.add_parser("all", help="Run full pipeline")
    a.add_argument("--force", action="store_true")
    a.set_defaults(func=cmd_all)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    settings.ensure_dirs()
    args.func(args)


if __name__ == "__main__":
    main()
