"""Does grouping states cost accuracy? One gradient-boosted payoff model per way of encoding the state.

Run after notebook 04 has written data/processed/state_base.parquet:

    python3 source/state_model_check.py A        # train to 2022, validate 2023, test 2024 on (the turnover + refi split)
    python3 source/state_model_check.py B        # train to 2018, validate 2019-21, test 2022 on (the first LightGBM split)

Writes reports/figures/state_groups/model_check_<split>.json, which notebook 04 reads. A third argument runs one
kind only (`python3 source/state_model_check.py A 0,1,2 turnover`) and writes model_check_<split>_<kind>.json;
a fourth limits the encodings (`... A 0,1,2 total tiers,index`).

Encodings: none | raw (one category per state) | spec (Puerto Rico & territories, NY, FL, TX, other) |
tiers (refinance tier + turnover tier, as ordered numbers) | index (refinance index + turnover index).
Models: total = all loan-months, the features of the team's Total-SMM model; turnover = loan-months with
incentive <= -0.5 pp only, plus lock-in, as in the team's turnover model.

scikit-learn's HistGradientBoostingClassifier stands in for LightGBM (the same kind of model): it needs no
install here, and the comparison between encodings is what matters. To keep fits short each model trains on every
payoff plus a random share of the other loan-months, reweighted; seeds vary that draw. State tiers and indexes
are fitted on the training months only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

import state_groups as sg

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed" / "state_base.parquet"   # written by notebook 04
OUT_DIR = ROOT / "reports" / "figures" / "state_groups"
SPLITS = {"A": ("2022-12", "2023-12"), "B": ("2018-12", "2021-12")}   # (last training month, last validation month)
NUM = ["age", "orig_upb", "fico", "oltv", "ocltv", "dti", "num_borrowers", "num_units", "month"]
CAT = ["first_time_buyer", "loan_purpose", "property_type", "occupancy", "channel"]
STATE = {"none": ([], []), "raw": ([], ["state_code"]), "spec": ([], ["spec_code"]),
         "tiers": (["state_refi", "state_turn"], []), "index": (["state_refi_idx", "state_turn_idx"], [])}
KEEP = {"total": 0.1, "turnover": 0.3}        # share of non-payoff training rows kept (every payoff is kept)
MAX_ITER = {"total": 300, "turnover": 150}
FIXED = {"total": 200, "turnover": 100}       # also scored at a fixed number of trees, away from the early stop
NAMED = ("NY", "FL", "TX", "CA", "PA", "CO", "WI")


def cpr(smm):
    return 100 * (1 - (1 - smm) ** 12)


def load(split: str) -> pl.DataFrame:
    train_end, valid_end = SPLITS[split]
    base = pl.read_parquet(BASE, columns=["period", "prev_upb", "payoff", "incentive", "prev_age", "state", "orig_upb", "fico", "oltv",
                                          "ocltv", "dti", "num_borrowers", "num_units", *CAT])
    groups = sg.fit_state_groups(sg.prepare(base), train_end)
    code = lambda c: pl.col(c).cast(pl.Utf8).replace("", None).cast(pl.Categorical).to_physical().cast(pl.Float32)
    return (sg.add_state_groups(base.with_columns(pl.col("state").cast(pl.Utf8)), groups)
              .with_columns(w=pl.col("prev_upb").cast(pl.Float64), age=pl.col("prev_age") + 1,
                            month=(pl.col("period") % 12 + 1).cast(pl.Float32), lockin=pl.col("incentive").clip(None, sg.NO_REFI),
                            spec=pl.when(pl.col("state").is_in(sg.TERRITORIES)).then(pl.lit("PR"))
                                   .when(pl.col("state").is_in(["NY", "FL", "TX"])).then(pl.col("state")).otherwise(pl.lit("other")))
              .with_columns(state_code=code("state"), spec_code=code("spec"), **{c: code(c) for c in CAT},
                            split=pl.when(pl.col("period") <= sg.month_index(train_end)).then(pl.lit("train"))
                                    .when(pl.col("period") <= sg.month_index(valid_end)).then(pl.lit("valid")).otherwise(pl.lit("test"))))


def matrix(frame, cols):
    return frame.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()


def by_state_miss(frame, p, rescale=False, mask=None):
    """Balance-weighted mean |predicted - actual| CPR across states with >= 2,000 loan-months.

    rescale=True first scales the predictions so the overall predicted speed equals the actual one: what is left
    is how well the model ranks states, not how far the overall level is off. `mask` restricts the rows.
    """
    if mask is not None:
        frame, p = frame.filter(pl.Series(mask)), p[mask]
    w, y = frame["w"].to_numpy(), frame["payoff"].to_numpy()
    if rescale:
        p = p * (w * y).sum() / (w * p).sum()
    t = (pl.DataFrame({"state": frame["state"], "w": w, "wy": w * y, "wp": w * p})
           .group_by("state").agg(pl.col("w", "wy", "wp").sum(), n=pl.len()).filter(pl.col("n") >= 2000))
    a, q, ww = cpr(t["wy"] / t["w"]).to_numpy(), cpr(t["wp"] / t["w"]).to_numpy(), t["w"].to_numpy()
    return float(np.sum(ww * np.abs(q - a)) / ww.sum())


def named(frame, p):
    w, y, st = frame["w"].to_numpy(), frame["payoff"].to_numpy(), frame["state"].to_numpy()
    return {s: [round(float(cpr((w[st == s] * y[st == s]).sum() / w[st == s].sum())), 2),
                round(float(cpr((w[st == s] * p[st == s]).sum() / w[st == s].sum())), 2)] for s in NAMED}


def run(df, kind, variant, seed):
    d = df if kind == "total" else df.filter(pl.col("incentive") <= sg.NO_REFI)
    num, cat = STATE[variant]
    num = NUM + (["incentive"] if kind == "total" else ["lockin"]) + num
    cat = CAT + cat
    tr, va, te = (d.filter(pl.col("split") == s) for s in ("train", "valid", "test"))
    y_all = tr["payoff"].to_numpy()
    keep = (y_all == 1) | (np.random.default_rng(seed).random(len(y_all)) < KEEP[kind])
    trs = tr.filter(pl.Series(keep))
    y = trs["payoff"].to_numpy()
    model = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=MAX_ITER[kind], max_leaf_nodes=63, min_samples_leaf=200,
                                           categorical_features=list(range(len(num), len(num) + len(cat))),
                                           early_stopping=False, random_state=0)
    model.fit(matrix(trs, num + cat), y, sample_weight=np.where(y == 1, 1.0, 1.0 / KEEP[kind]))
    x_va, y_va = matrix(va, num + cat), va["payoff"].to_numpy()
    losses = [log_loss(y_va, p[:, 1], labels=[0, 1]) for p in model.staged_predict_proba(x_va)]
    best = int(np.argmin(losses))   # trees are added until the validation loss stops improving
    res = {"kind": kind, "variant": variant, "seed": seed, "best_iter": best + 1, "max_iter": MAX_ITER[kind], "train_rows": int(len(y))}
    for name, frame, x in [("valid", va, x_va), ("test", te, matrix(te, num + cat))]:
        yy, w, inc = frame["payoff"].to_numpy(), frame["w"].to_numpy(), frame["incentive"].to_numpy()
        stops = [(best, name), (FIXED[kind] - 1, f"{name}_fixed")]
        for i, p in enumerate(model.staged_predict_proba(x)):
            for label in [lab for j, lab in stops if j == i]:
                p = p[:, 1].copy() if p.ndim == 2 else p
                m = {"log_loss": log_loss(yy, p, labels=[0, 1]), "auc": roc_auc_score(yy, p),
                     "actual_cpr": float(cpr((w * yy).sum() / w.sum())), "pred_cpr": float(cpr((w * p).sum() / w.sum())),
                     "state_miss": by_state_miss(frame, p), "state_miss_rescaled": by_state_miss(frame, p, rescale=True),
                     "named": named(frame, p)}
                if kind == "total":   # how well states are ranked among loans in the money and among loans out of the money
                    m["state_miss_itm"] = by_state_miss(frame, p, rescale=True, mask=inc >= sg.IN_MONEY)
                    m["state_miss_otm"] = by_state_miss(frame, p, rescale=True, mask=inc <= sg.NO_REFI)
                res[label] = m
            if i >= max(j for j, _ in stops):
                break
    return res


def main(split: str, seeds=(0, 1, 2), kinds=("turnover", "total"), variants=tuple(STATE)) -> None:
    t0 = time.time()
    df = load(split)
    tag = "".join(f"_{k}" for k in kinds if len(kinds) == 1) + "".join(f"_{v}" for v in variants if len(variants) < len(STATE))
    out = OUT_DIR / f"model_check_{split}{tag}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for kind in kinds:
        for seed in seeds:
            for variant in variants:
                r = run(df, kind, variant, seed)
                results.append(r)
                print(f"{split} {kind:8s} {variant:6s} seed {seed} trees {r['best_iter']:3d} | test log loss {r['test']['log_loss']:.6f} "
                      f"CPR {r['test']['pred_cpr']:.2f} vs {r['test']['actual_cpr']:.2f} | state miss {r['test']['state_miss']:.3f} "
                      f"(rescaled {r['test']['state_miss_rescaled']:.3f}) | {time.time() - t0:.0f}s", flush=True)
                out.write_text(json.dumps({"split": split, "train_end": SPLITS[split][0], "valid_end": SPLITS[split][1],
                                           "model": "sklearn HistGradientBoostingClassifier", "results": results}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A",
         seeds=tuple(int(s) for s in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2),
         kinds=tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("turnover", "total"),
         variants=tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else tuple(STATE))
