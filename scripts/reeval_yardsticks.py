"""Re-evaluate a trained run's best checkpoint with the D-35 yardsticks on its 96 validation dates.

    python scripts/reeval_yardsticks.py p4-gen4-F4-s0 model/p4_gen4.yaml

Prints the level-corrected baseline, the run's validation parts, its skill under the D-35 metric, and the
simulated vs realised co-movement from one pooled estimator. Writes nothing.
"""
from __future__ import annotations

import contextlib
import sys

import torch

from marketcast.eval.folds import split_rows
from marketcast.eval.score import load_run
from marketcast.train.data_loader import Store, StoreDataset, loader
from marketcast.model.marketcast import MarketCast, ModelConfig
from marketcast.train.loop import evaluate, level_correct_baseline, resolve_config


def main(run: str, config: str, overrides: list[str]) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_run(run, dev)
    cfg = resolve_config(config, overrides, False)          # e.g. train.eval_dates=48 train.eval_samples=8 on a CPU
    tc = cfg["train"]
    store = Store(ck["fold"], tuple(tc["edges"]), tc["universe"])
    split = split_rows(ck["fold"], store.dates)
    tr = split.train[split.train >= 60 + 252]
    va = split.val[:: max(1, len(split.val) // int(tc["eval_dates"]))][: int(tc["eval_dates"])]
    mk = dict(use_edges=tuple(tc["edges"]), universe=tc["universe"], max_nodes=tc.get("max_nodes"))
    ds_tr = StoreDataset(ck["fold"], tr, train=True, k_steps=1, **mk)
    dl_va = loader(StoreDataset(ck["fold"], va, train=True, k_steps=1, **mk), shuffle=False, workers=0)
    norm = (torch.from_numpy(ck["norm_median"]).to(dev), torch.from_numpy(ck["norm_scale"]).to(dev))
    amp = contextlib.nullcontext
    ref_model = MarketCast(ModelConfig(**ck["model_cfg"])).to(dev)     # untrained copy of the same architecture
    levels = level_correct_baseline(ref_model, ds_tr)
    print("level (target / EWMA) from training dates:", {h: round(c, 3) for h, c in levels.items()}, flush=True)
    ref = evaluate(ref_model, dl_va, tc, norm, dev, amp)
    ref["metric_raw"], ref["metric"] = ref["metric"], 1.0
    print("baseline:", {k: round(v, 4) for k, v in ref.items()}, flush=True)
    if "--ref-only" in sys.argv:
        return 0
    ev = evaluate(model, dl_va, tc, norm, dev, amp, ref=ref)
    print("model   :", {k: round(v, 4) for k, v in ev.items()}, flush=True)
    print(f"\nskill (D-35 metric) {100 * (1 - ev['metric']):+.1f} %")
    for p in tc["metric_parts"]:
        if p in ev and p in ref:
            print(f"  {p:12s} {ev[p]:.4f} vs {ref[p]:.4f}  {100 * (ev[p] / ref[p] - 1):+.1f} %")
    print(f"co-movement, one pooled estimator: simulated {ev.get('xcorr', float('nan')):.3f}  realised {ev.get('xcorr_real', float('nan')):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2], [a for a in sys.argv[3:] if not a.startswith("--")]))
