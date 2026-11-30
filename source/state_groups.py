"""State speed groups: how fast each state refinances and turns over, relative to similar loans elsewhere.

Why
---
One category per state gives a model 54 small groups to fit. Specified pools are traded the other way round:
four geographies that refinance slowly (New York, Puerto Rico, Florida, Texas) are sold as their own stories, and
the rest are not. This module measures each state's speed against similar loans in other states and turns it
into a few ordered tiers and a numeric index, one set for refinancing and one for turnover, because the two do
not rank states the same way (Florida and Texas refinance slowly but turn over at or above the average speed).

Method (model-free, as in notebook 03)
--------------------------------------
* Relative speed of a state = its prepaid balance / the balance that would have prepaid had its loans paid off
  at the speed of loans in OTHER states in the same cell (leave-one-state-out), where a cell is
  month x incentive bucket (0.25 pp) x loan-size bucket. 1.0 = same speed as similar loans elsewhere.
* Refinance index: loan-months in the money by 0.5 pp or more, all training years (the ranking is stable).
* Turnover index: loan-months 0.5 pp or more out of the money (no reason to refinance, the rule of the team's
  turnover model), last four training years only, because the geography of turnover drifts (California went
  from average to slow once rates rose in 2022).
* States with few payoffs are shrunk toward 1.0 (empirical Bayes), so a noisy small state cannot land in an
  extreme tier.
* Everything is fitted on the training months only: `fit_state_groups(frame, train_end)`.

Use
---
    from state_groups import add_state_groups
    frame = add_state_groups(frame)          # adds state_refi, state_turn (tiers) and state_refi_idx, state_turn_idx
Then give the refinance model `state_refi` (or `state_refi_idx`) and the turnover model `state_turn` (or
`state_turn_idx`) as ordinary numeric features in place of `state`. `STATE_GROUPS` holds the table fitted on the
fixed 1% Fannie sample, 30-year loans, months to 2022-12; refit with `fit_state_groups` if the training window changes.
The speeds are measured at a given loan size (the Midwest is fast for its loan size, average without that control),
so use them in models that also carry loan size. Notebook 04 has the evidence and the caveats.
"""
from __future__ import annotations

import numpy as np
import polars as pl

NO_REFI = -0.5   # incentive (pp) at or below which a loan has no reason to refinance (as in the turnover model)
IN_MONEY = 0.5   # incentive (pp) at or above which a loan counts for the refinance index
SIZE_CUTS = [100e3, 150e3, 200e3, 275e3, 400e3, 550e3]   # original balance buckets; a loan exactly on a cut goes in the lower one
TERRITORIES = ["PR", "VI", "GU"]
NAMED = {"NY": 2, "FL": 3, "TX": 4}     # the specified-pool states keep their own refinance tier (Puerto Rico: tier 1)
REFI_CUTS = [0.90, 1.10, 1.30]          # other states: slow | average | fast | very fast
TURN_CUTS = [0.85, 0.95, 1.05, 1.15]    # very slow | slow | average | fast | very fast
REFI_TIERS = {1: "Puerto Rico & territories", 2: "New York", 3: "Florida", 4: "Texas", 5: "slow", 6: "average", 7: "fast",
              8: "very fast"}
TURN_TIERS = {1: "very slow", 2: "slow", 3: "average", 4: "fast", 5: "very fast"}
TURN_YEARS = 4       # training years behind the turnover index
MAX_SPREAD = 0.25    # cap on the estimated spread of true state effects (a thin window can overstate it)


def month_index(yyyy_mm: str) -> int:
    y, m = map(int, yyyy_mm.split("-"))
    return y * 12 + m - 1


def relative_speed(frame: pl.DataFrame, by: str = "state", cell: tuple[str, ...] = ("month", "inc_b", "size_b")) -> pl.DataFrame:
    """Actual / expected prepaid balance per `by`; expected uses loans outside that group in the same cell.

    `frame` needs `w` (balance at t-1), `event` (0/1 payoff in month t) and the `cell` columns. Returns one row
    per group with R (relative speed), se (its approximate standard error), exp (expected prepaid balance) and
    npay (number of payoffs). Cells where the group is alone are dropped.
    """
    keys = list(cell)
    cs = frame.group_by(keys + [by]).agg(W=pl.col("w").sum(), P=(pl.col("w") * pl.col("event")).sum(),
                                         W2=(pl.col("w") ** 2).sum(), n=pl.len(), npay=pl.col("event").sum())
    c = cs.group_by(keys).agg(Wc=pl.col("W").sum(), Pc=pl.col("P").sum())
    j = (cs.join(c, on=keys).filter(pl.col("Wc") - pl.col("W") > 0)
           .with_columns(s=(pl.col("Pc") - pl.col("P")) / (pl.col("Wc") - pl.col("W"))))
    return (j.group_by(by)
             .agg(act=pl.col("P").sum(), exp=(pl.col("W") * pl.col("s")).sum(),
                  var=(pl.col("W2") * pl.col("s") * (1 - pl.col("s"))).sum(), n=pl.col("n").sum(), npay=pl.col("npay").sum())
             .with_columns(R=pl.col("act") / pl.col("exp"), se=pl.col("var").sqrt() / pl.col("exp"))
             .drop("var"))


def shrink(r: pl.DataFrame) -> pl.DataFrame:
    """Add `idx`: relative speed shrunk toward 1.0, more for groups with a large standard error."""
    R, se, w = r["R"].to_numpy(), r["se"].to_numpy(), r["exp"].to_numpy()
    ok = np.isfinite(R) & np.isfinite(se)
    mu = np.average(R[ok], weights=w[ok])
    tau2 = np.average((R[ok] - mu) ** 2, weights=w[ok]) - np.average(se[ok] ** 2, weights=w[ok])   # spread beyond noise
    tau2 = min(max(tau2, 1e-6), MAX_SPREAD ** 2)
    return r.with_columns(idx=1 + (pl.col("R") - 1) * tau2 / (tau2 + pl.col("se") ** 2))


def prepare(frame: pl.DataFrame, month: str = "period", weight: str = "prev_upb", event: str = "payoff") -> pl.DataFrame:
    """Rename to the names used here and add the incentive and loan-size buckets.

    Our base table: month="period", weight="prev_upb", event="payoff". The combined model table on main:
    month="t", weight="exposure", event="prepay". `frame` also needs `incentive`, `orig_upb` and `state`.
    """
    return (frame.select(month=pl.col(month).cast(pl.Int32), w=pl.col(weight).cast(pl.Float64), event=pl.col(event).cast(pl.Int8),
                         incentive=pl.col("incentive").cast(pl.Float64), orig_upb=pl.col("orig_upb").cast(pl.Float64),
                         state=pl.col("state").cast(pl.Utf8))
                 .with_columns(inc_b=((pl.col("incentive") * 4).floor() / 4).clip(-3.0, 3.0),
                               size_b=pl.sum_horizontal([(pl.col("orig_upb") > c).cast(pl.Int8) for c in SIZE_CUTS])))


def fit_state_groups(frame: pl.DataFrame, train_end: str, refi_start: str = "2000-01", turn_start: str | None = None) -> pl.DataFrame:
    """State table (indexes and tiers) from a `prepare`d frame, using months up to `train_end` ("YYYY-MM") only.

    `turn_start`: first month behind the turnover index; None = the last `TURN_YEARS` years up to `train_end`.
    """
    end = month_index(train_end)
    first = {"refi": month_index(refi_start), "turn": end - 12 * TURN_YEARS + 1 if turn_start is None else month_index(turn_start)}
    out = None
    for name, region in [("refi", pl.col("incentive") >= IN_MONEY), ("turn", pl.col("incentive") <= NO_REFI)]:
        d = frame.filter(pl.col("month").is_between(first[name], end) & region)
        r = shrink(relative_speed(d)).select("state", **{f"{name}_raw": "R", f"{name}_se": "se", f"{name}_npay": "npay", f"{name}_idx": "idx"})
        out = r if out is None else out.join(r, on="state", how="full", coalesce=True)
    cut = lambda col, cuts: pl.sum_horizontal([(pl.col(col) >= c).cast(pl.Int8) for c in cuts])
    return (out.with_columns(pl.col("refi_idx", "turn_idx").fill_null(1.0))
               .with_columns(refi_tier=pl.when(pl.col("state").is_in(TERRITORIES)).then(1)
                                         .otherwise(pl.col("state").replace_strict(NAMED, default=None, return_dtype=pl.Int8)
                                                      .fill_null(5 + cut("refi_idx", REFI_CUTS))).cast(pl.Int8),
                             turn_tier=(1 + cut("turn_idx", TURN_CUTS)).cast(pl.Int8))
               .sort("refi_tier", "refi_idx"))


# Fitted on the fixed 1% Fannie sample (30-year loans), months 2000-02 to 2022-12 (turnover: 2019-01 to 2022-12).
# state: (refi_tier, turn_tier, refi_idx, turn_idx). Regenerate with notebooks/04_state_groups.ipynb.
STATE_GROUPS: dict[str, tuple[int, int, float, float]] = {
    "PR": (1, 2, 0.381, 0.898),
    "VI": (1, 3, 0.496, 1.007),
    "GU": (1, 3, 0.911, 0.995),
    "NY": (2, 2, 0.587, 0.909),
    "FL": (3, 4, 0.753, 1.072),
    "TX": (4, 3, 0.866, 1.048),
    "HI": (5, 2, 0.796, 0.919),
    "WV": (5, 2, 0.834, 0.936),
    "DC": (5, 3, 0.857, 1.025),
    "NJ": (5, 1, 0.858, 0.795),
    "DE": (5, 2, 0.862, 0.894),
    "OK": (5, 2, 0.873, 0.929),
    "CT": (5, 2, 0.873, 0.901),
    "MS": (5, 3, 0.879, 0.954),
    "NM": (5, 3, 0.887, 1.030),
    "LA": (6, 2, 0.901, 0.920),
    "AK": (6, 2, 0.907, 0.912),
    "NV": (6, 2, 0.917, 0.934),
    "GA": (6, 4, 0.928, 1.086),
    "RI": (6, 2, 0.947, 0.930),
    "MD": (6, 3, 0.948, 0.978),
    "AL": (6, 5, 0.953, 1.199),
    "PA": (6, 1, 0.955, 0.768),
    "SC": (6, 3, 0.964, 1.001),
    "VA": (6, 4, 0.985, 1.089),
    "AR": (6, 4, 0.993, 1.076),
    "OH": (6, 3, 1.046, 0.964),
    "VT": (6, 3, 1.048, 1.016),
    "NC": (6, 3, 1.049, 1.017),
    "NH": (6, 3, 1.073, 0.982),
    "TN": (6, 4, 1.080, 1.118),
    "ME": (6, 3, 1.085, 1.024),
    "MT": (6, 4, 1.090, 1.108),
    "OR": (6, 3, 1.091, 0.991),
    "CA": (6, 2, 1.096, 0.923),
    "WA": (6, 3, 1.096, 1.017),
    "MA": (7, 3, 1.127, 0.985),
    "WY": (7, 4, 1.131, 1.081),
    "MN": (7, 2, 1.135, 0.942),
    "IN": (7, 3, 1.162, 1.039),
    "ID": (7, 4, 1.168, 1.149),
    "IL": (7, 2, 1.170, 0.943),
    "ND": (7, 3, 1.177, 1.028),
    "AZ": (7, 5, 1.185, 1.240),
    "KY": (7, 3, 1.186, 0.967),
    "MI": (7, 2, 1.210, 0.903),
    "KS": (7, 4, 1.221, 1.073),
    "CO": (7, 5, 1.241, 1.232),
    "IA": (8, 2, 1.332, 0.928),
    "UT": (8, 5, 1.347, 1.164),
    "MO": (8, 4, 1.349, 1.082),
    "NE": (8, 3, 1.392, 1.003),
    "WI": (8, 4, 1.448, 1.062),
    "SD": (8, 4, 1.456, 1.071),
}


def state_table() -> pl.DataFrame:
    """`STATE_GROUPS` as a frame: state, state_refi, state_turn, state_refi_idx, state_turn_idx."""
    return pl.DataFrame([(s, *v) for s, v in STATE_GROUPS.items()], orient="row",
                        schema={"state": pl.Utf8, "state_refi": pl.Int8, "state_turn": pl.Int8,
                                "state_refi_idx": pl.Float32, "state_turn_idx": pl.Float32})


def add_state_groups(frame: pl.DataFrame, table: pl.DataFrame | None = None, state: str = "state") -> pl.DataFrame:
    """Add the tier and index columns for each row's state. Unknown states get the average tier and an index of 1.0.

    `table`: output of `fit_state_groups` (to use a refit) or None for the stored `STATE_GROUPS`.
    """
    t = state_table() if table is None else table.select(
        "state", state_refi="refi_tier", state_turn="turn_tier",
        state_refi_idx=pl.col("refi_idx").cast(pl.Float32), state_turn_idx=pl.col("turn_idx").cast(pl.Float32))
    key = pl.col(state).cast(pl.Utf8)
    return (frame.join(t.rename({"state": "_state"}), left_on=key, right_on="_state", how="left")
                 .drop("_state")
                 .with_columns(pl.col("state_refi").fill_null(6), pl.col("state_turn").fill_null(3),
                               pl.col("state_refi_idx", "state_turn_idx").fill_null(1.0)))
