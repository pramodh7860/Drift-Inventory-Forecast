"""Headless experiment for the paper: how much does forecast cost degrade under drift,
and how much do periodic / drift-triggered retraining win back?

    python3 experiment.py                         # synthetic data, ~3-5 minutes
    python3 experiment.py --m5-dir ./m5 --store CA_1
    python3 experiment.py --quick                 # 1 seed, 2 drift sizes (about 1 minute)

Writes results/results.csv and results/summary.md
"""
import argparse
import os

import numpy as np
import pandas as pd

import live_demo as ld


def run_one(base_args, factor, scale_free, seed, pre_days, post_days):
    argv = ["--delay", "0", "--seed", str(seed)] + base_args
    if scale_free:
        argv.append("--scale-free")
    a = ld.make_parser().parse_args(argv)
    sim = ld.Sim(a)
    for _ in range(pre_days):
        sim.step()
    pre = {k: (e.cum_cost, e.cum_sales) for k, e in sim.engines.items()}
    pre_stats = {k: (e.retrains, e.train_secs, e.pred_secs, e.pred_n)
                 for k, e in sim.engines.items()}
    if factor != 1.0:
        sim.set_drift(factor, True)
    for _ in range(post_days):
        sim.step()
    rows = []
    for k, e in sim.engines.items():
        rows.append(dict(
            features="scale-free" if scale_free else "raw", drift_factor=factor, seed=seed, strategy=k,
            pre_cost=pre[k][0] / pre[k][1],
            post_cost=(e.cum_cost - pre[k][0]) / (e.cum_sales - pre[k][1]),
            retrains=e.retrains - pre_stats[k][0],
            train_s=e.train_secs - pre_stats[k][1],
            pred_ms=1000 * (e.pred_secs - pre_stats[k][2]) /
                    max(e.pred_n - pre_stats[k][3], 1)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m5-dir"); p.add_argument("--store", default="CA_1")
    p.add_argument("--n-items", type=int, default=50)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--pre", type=int, default=120, help="days before drift is injected")
    p.add_argument("--post", type=int, default=250, help="days after drift is injected")
    p.add_argument("--factors", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5])
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.seeds, a.factors = 1, [1.0, 2.5]
    base = ["--n-items", str(a.n_items), "--item-seed", "42",
            "--days", str(a.pre + a.post + 600)]
    if a.m5_dir:
        base += ["--m5-dir", a.m5_dir, "--store", a.store]
    rows = []
    for sf in (False, True):
        for f in a.factors:
            for s in range(a.seeds):
                print(f"features={'scale-free' if sf else 'raw'} drift x{f} seed {s} ...", flush=True)
                rows += run_one(base, f, sf, s, a.pre, a.post)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/results.csv", index=False)
    group_keys = ["features", "drift_factor", "strategy"]
    metrics = ["pre_cost", "post_cost", "retrains", "train_s", "pred_ms"]
    g = df.groupby(group_keys)[metrics].agg(["mean", "std"])
    g.columns = [f"{metric}_{stat}" for metric, stat in g.columns]
    g = g.reset_index()

    st = g[g.strategy == "static"].set_index(
        ["features", "drift_factor"]
    )["post_cost_mean"]

    g["recovered_vs_static_%"] = [
        100 * (st[(r.features, r.drift_factor)] - r.post_cost_mean) /
        max(st[(r.features, r.drift_factor)] - r.pre_cost_mean, 1e-9)
        if (
            r.drift_factor != 1.0
            and r.strategy != "static"
            and (st[(r.features, r.drift_factor)] - r.pre_cost_mean) > 1e-9
        ) else np.nan
        for r in g.itertuples()
    ]
    g = g.round(3)
    cols = [
        "features", "drift_factor", "strategy",
        "pre_cost_mean", "pre_cost_std",
        "post_cost_mean", "post_cost_std",
        "recovered_vs_static_%",
        "retrains_mean", "retrains_std",
        "train_s_mean", "train_s_std",
        "pred_ms_mean", "pred_ms_std"
    ]
    try:
        md = g[cols].to_markdown(index=False)
    except ImportError:  # tabulate not installed
        md = g[cols].to_string(index=False)
    with open("results/summary.md", "w") as fh:
        fh.write(md + "\n")
    print("\ncost = (stock-out cost x4 + holding cost x1) / units sold; lower is better\n")
    print(g[cols].to_string(index=False))
    print("\nSaved results/results.csv and results/summary.md")


if __name__ == "__main__":
    main()
