"""Single entry point: python -m marketcast <group> <command>   (07 §2).

Every command is re-runnable and idempotent. Heavy imports happen inside the handlers so `--help` is instant
and the data PC (no GPU, CPU torch only) never needs the training stack for data commands.

PIPELINE ORDER (each step reads only what earlier steps wrote; `data all` runs the data block in order)
    data build-panel -> data calendar -> data master -> data universe -> data sectors -> data derivatives
    -> data global -> folds make -> targets build -> features build -> graph build
    -> baselines run -> train -> eval score -> eval scorecard
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from marketcast import ROOT, __version__


def _run_script(name: str, extra: list[str]) -> int:
    return subprocess.call([sys.executable, str(ROOT / "scripts" / name), *extra])


def _data_all(a) -> int:
    """The whole data foundation in dependency order (P0.3 - P2.2). Safe to re-run: finished stages are skipped
    or cheaply rebuilt."""
    from marketcast.data import build_panel, calendar, derivatives, global_align, sector_map, security_master, universe
    from marketcast.eval import folds
    from marketcast.targets import build as tbuild

    build_panel.main(force=a.force, workers=a.workers)
    for step in (calendar.main, security_master.main, universe.main, sector_map.main, derivatives.main,
                 global_align.main, folds.main, tbuild.main):
        rc = step()
        if rc:
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="marketcast", description=f"MarketCast {__version__}")
    sub = ap.add_subparsers(dest="group", required=True)

    d = sub.add_parser("data", help="data foundation (P0-P1)").add_subparsers(dest="cmd", required=True)
    d.add_parser("inventory", help="P0.1 raw download inventory -> reports/P0_raw_inventory.md").add_argument("--out", default=None)
    bp = d.add_parser("build-panel", help="P0.3 raw -> data/processed (per-year, resumable)")
    bp.add_argument("--only", default="fred,indices,equity,fo")
    bp.add_argument("--force", action="store_true", help="re-parse years even if their output is up to date")
    bp.add_argument("--workers", type=int, default=4)
    for name, hlp in [("calendar", "P1.1 trading calendar + index aliases"), ("master", "P1.2 security master, symbol history"),
                      ("universe", "P1.5 MC500 / MC1000"), ("sectors", "P1.6 sector map"), ("derivatives", "P1.7 F&O features"),
                      ("global", "P1.8 global/macro PIT alignment"), ("validate", "rewrite reports/data_quality.txt")]:
        d.add_parser(name, help=hlp)
    da = d.add_parser("all", help="run the whole data foundation in order (build-panel ... targets)")
    da.add_argument("--force", action="store_true")
    da.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("pit", help="PIT store").add_subparsers(dest="cmd", required=True)
    p.add_parser("check", help="property test of as-of queries on the live store").add_argument("--n", type=int, default=2000)

    sub.add_parser("folds", help="P2.2 folds and held-out list").add_subparsers(dest="cmd", required=True).add_parser("make")
    sub.add_parser("targets", help="P2.1 returns, masks, targets").add_subparsers(dest="cmd", required=True).add_parser("build")
    sub.add_parser("features", help="P3.1 feature store").add_subparsers(dest="cmd", required=True).add_parser("build")
    gr = sub.add_parser("graph", help="P3.2 sector fabric caches").add_subparsers(dest="cmd", required=True)
    gr.add_parser("build", help="tree.json + corr.npz")
    gr.add_parser("loadings", help="Q4.1 estimated loadings and sector correlations -> data/graph/loadings.npz + reports/loadings_report.md")
    gr.add_parser("dependence", help="D-38 dependence values of the web -> data/graph/dependence.npz + reports/sector_web_dependence.md")

    b = sub.add_parser("baselines", help="P2.5 baselines").add_subparsers(dest="cmd", required=True)
    br = b.add_parser("run", help="score a baseline on walk-forward folds")
    br.add_argument("--model", required=True, help="B0, B0g, B1, B2, B5")
    br.add_argument("--folds", default="fast", help="fast | all | comma list (F2,F4)")
    br.add_argument("--split", default="test", choices=["val", "test"])
    br.add_argument("--paths", type=int, default=256)
    br.add_argument("--every", type=int, default=1, help="score every n-th decision date (speed)")
    br.add_argument("--horizon", type=int, default=None, help="D-37: 63 / 126 / 252 adds long horizons on that layout (id <model>_L<h>)")

    t = sub.add_parser("train", help="P3.4 / P4 training (run on the GPU machine)")
    t.add_argument("--config", default="model/p4_gen.yaml")
    t.add_argument("--fold", default="F4")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint")
    t.add_argument("--smoke", action="store_true", help="tiny model, a few steps, CPU-friendly: checks the code path only")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value, e.g. train.max_steps=200")

    ca = sub.add_parser("cache", help="Q4.2 embed every pre-vault date with a run's own trunk -> runs/<run>/emb/")
    ca.add_argument("--run", required=True, help="run directory under runs/ (its fold's own trunk)")
    ca.add_argument("--device", default="auto")
    ca.add_argument("--max-rows", type=int, default=None, help="only the last n rows (smoke / timing)")
    ca.add_argument("--out", default=None)
    ca.add_argument("--extend-to", default=None, help="append rows up to this date (never the vault) to the existing cache")

    qq = sub.add_parser("q", help="MarketCast-Q heads on cached embeddings (spec 11 Q4)").add_subparsers(dest="cmd", required=True)
    qt = qq.add_parser("train", help="train Q heads for one fold -> runs/<name>-<fold>-s<seed>/")
    qt.add_argument("--fold", required=True)
    qt.add_argument("--config", default="model/q1.yaml")
    qt.add_argument("--seed", type=int, default=0)
    qsc = qq.add_parser("score", help="score a Q run (short and _L252 layouts) or the untrained q0 ablation")
    qsc.add_argument("--run", default=None)
    qsc.add_argument("--fold", default=None, help="with --untrained")
    qsc.add_argument("--untrained", action="store_true", help="q0: heads at initialisation (= B0 marginals) + tide + copula")
    qsc.add_argument("--split", default="val", choices=["val", "test"])
    qsc.add_argument("--every", type=int, default=5)
    qsc.add_argument("--paths", type=int, default=256)
    qsc.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("eval", help="scoring and scorecards").add_subparsers(dest="cmd", required=True)
    es = e.add_parser("score", help="score a trained run's checkpoint on a fold split")
    es.add_argument("--run", required=True, help="run directory under runs/")
    es.add_argument("--split", default="val", choices=["val", "test"])
    es.add_argument("--paths", type=int, default=16)
    es.add_argument("--every", type=int, default=5)
    es.add_argument("--variant", default="hybrid", choices=["hybrid", "paths"], help="D-37: direct heads (hybrid) or rollout paths only")
    es.add_argument("--horizon", type=int, default=None, help="D-37 fold layout: 126 / 252 = long test year (scores in <run>_L<h>)")
    eca = e.add_parser("calibrate", help="D-37 adaptive conformal coverage (raw vs ACI) from a score file")
    eca.add_argument("--model", required=True, help="score folder under reports/scores/")
    eca.add_argument("--fold", default="F4")
    eca.add_argument("--split", default="val", choices=["val", "test"])
    eca.add_argument("--every", type=int, default=5, help="the score file's date spacing (sets the resolution lag)")
    esw = e.add_parser("swing", help="D-37 swing-trend calls with evidence, or their walk-forward track record")
    esw.add_argument("--run", required=True)
    esw.add_argument("--date", default=None, help="decision date to explain (YYYY-MM-DD)")
    esw.add_argument("--backtest", default=None, choices=["val", "test"], help="write the track record on this split")
    esw.add_argument("--every", type=int, default=10)
    esw.add_argument("--paths", type=int, default=64)
    eq = e.add_parser("compare", help="compare models with references on identical (date, stock, horizon) cells")
    eq.add_argument("--models", required=True, help="comma list of score folders, e.g. p3-det-F4-s0")
    eq.add_argument("--vs", required=True, help="comma list of references, e.g. B0,B5")
    eq.add_argument("--fold", default="F4")
    eq.add_argument("--split", default="val", choices=["val", "test"])
    eq.add_argument("--out", default=None, help="optional markdown report path")
    eg = e.add_parser("gate", help="D-40 / D-43 pre-registered skill gate on pooled folds -> reports/D40_gate.md")
    eg.add_argument("--model", default="p5-hybrid-{fold}-s0", help="score folder, {fold} filled per fold")
    eg.add_argument("--folds", default="F5,F6,F7")
    eg.add_argument("--no-confirm", action="store_true", help="skip the test-year confirmation read")
    eg.add_argument("--out", default=None)
    eg.add_argument("--spec", default="d40", choices=["d40", "d46"], help="pre-registered gate: d40 (h20 / h63) or d46 (two weeks, h10)")
    eg.add_argument("--dm", default="ewc", choices=["ewc", "nw"], help="DM variance: ewc (D-48 default) or nw (pre-2026-12-06 reports)")
    ec = e.add_parser("scorecard", help="aggregate reports/scores/* into a markdown scorecard")
    ec.add_argument("--out", default=None)

    ap_app = sub.add_parser("app", help="local research dashboard in the browser (this PC only)")
    ap_app.add_argument("--port", type=int, default=8765)
    ap_app.add_argument("--no-browser", action="store_true", help="do not open a browser tab")

    ni = sub.add_parser("nightly", help="Q6 nightly data update: download, intraday top-up, rebuild, history check")
    ni.add_argument("--dry-run", action="store_true")
    ni.add_argument("--skip-download", action="store_true")
    ni.add_argument("--skip-intraday", action="store_true")
    it = sub.add_parser("intraday", help="D-45 daily summaries of the Angel One 15-minute bars")
    it.add_argument("action", choices=["build"])
    lv = sub.add_parser("live", help="Trader's hub: fit the intraday HAR volatility model (live/har.py)")
    lv.add_argument("action", choices=["fit"])
    fi = sub.add_parser("filings", help="D-50 company filings from NSE's announcements RSS (poll / pdfs / loop)")
    fi.add_argument("action", choices=["poll", "pdfs", "loop"])
    fi.add_argument("--limit", type=int, default=None)
    fi.add_argument("--every", type=int, default=300, help="loop: seconds between polls")
    sub.add_parser("env", help="environment report (scripts/check_env.py)")
    sub.add_parser("status", help="plan status (dev_plan/plan_status.py --next)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    g, c = a.group, getattr(a, "cmd", None)
    if g == "data":
        if c == "inventory":
            from marketcast.data.inventory import write_report

            print(write_report(a.out))
            return 0
        if c == "build-panel":
            from marketcast.data.build_panel import main as m

            return m(a.only, a.force, a.workers)
        if c == "validate":
            from marketcast.data.build_panel import quality_report

            print(quality_report())
            return 0
        if c == "all":
            return _data_all(a)
        mod = {"calendar": "calendar", "master": "security_master", "universe": "universe", "sectors": "sector_map",
               "derivatives": "derivatives", "global": "global_align"}[c]
        import importlib

        return importlib.import_module(f"marketcast.data.{mod}").main()
    if g == "pit":
        from marketcast.pit.store import check

        res = check(a.n)
        print(res)
        return 1 if res["violations"] else 0
    if g == "folds":
        from marketcast.eval.folds import main as m

        return m()
    if g == "targets":
        from marketcast.targets.build import main as m

        return m()
    if g == "features":
        from marketcast.features.build import main as m

        return m()
    if g == "graph":
        if c == "dependence":
            from marketcast.graph.dependence import main as m
        elif c == "loadings":
            from marketcast.graph.loadings import main as m
        else:
            from marketcast.graph.fabric import main as m

        return m()
    if g == "baselines":
        from marketcast.baselines.run import main as m

        return m(a.model, a.folds, a.split, a.paths, a.every, a.horizon)
    if g == "train":
        from marketcast.train.loop import main as m

        return m(a.config, a.fold, a.seed, a.resume, a.smoke, a.set)
    if g == "q":
        from marketcast.train.q_train import main as m

        if c == "train":
            return m("train", fold=a.fold, config=a.config, seed=a.seed)
        return m("score", fold=a.fold, run=a.run, split=a.split, every=a.every, paths=a.paths, untrained=a.untrained, seed=a.seed)
    if g == "cache":
        from marketcast.train.cache_embeddings import main as m

        return m(a.run, a.device, a.max_rows, a.out, a.extend_to)
    if g == "eval":
        if c == "score":
            from marketcast.eval.score import score_run

            return score_run(a.run, a.split, a.paths, a.every, variant=a.variant, horizon=a.horizon)
        if c == "calibrate":
            from marketcast.eval.conformal import main as m

            return m(a.model, a.fold, a.split, a.every)
        if c == "swing":
            from marketcast.readout.swing import main as m

            return m(a.run, a.date, a.backtest, a.every, a.paths)
        if c == "compare":
            from marketcast.eval.compare import main as m

            return m(a.models, a.vs, a.fold, a.split, a.out)
        if c == "gate":
            from marketcast.eval.gate import main as m

            return m(a.model, a.folds, not a.no_confirm, a.out, a.spec, a.dm)
        from marketcast.eval.scorecard import main as m

        return m(a.out)
    if g == "app":
        from marketcast.app.server import main as m

        return m(a.port, not a.no_browser)
    if g == "nightly":
        from marketcast.nightly import main as nm

        return nm(a.dry_run, a.skip_download, a.skip_intraday)
    if g == "intraday":
        from marketcast.data.intraday import build

        print(f"built {build()}")
        return 0
    if g == "live":
        from marketcast.live.har import fit

        m = fit()
        print(f"fitted on {m['n_stocks']} stocks; report: reports/live_har.md")
        return 0
    if g == "filings":
        from marketcast.data.filings import main as fm

        return fm(a.action, a.limit, a.every)
    if g == "env":
        return _run_script("check_env.py", [])
    if g == "status":
        return subprocess.call([sys.executable, str(ROOT / "dev_plan" / "plan_status.py"), "--next"])
    return 1
