"""Score the pit-call models against simple baselines on a held-out season.

    python -m pitstrat.evaluate                  # tune: train 2023-24, score 2025
    python -m pitstrat.evaluate --test           # final: train 2023-25, score 2026

Two questions, two models:

1. The 3-lap call. On every lap: will this driver pit on one of the next 3
   laps? Scored on all stops, and on planned stops only, because stops under
   a safety car, for weather, or after damage can't be seen 3 laps out.

   Baselines:
     rate    the training base rate for every row (the Brier floor to beat)
     stint   "pit at the usual stint length": logistic regression on how far
             the tyres are past the median stint for this compound at this
             circuit in earlier races
     follow  "cover the car ahead": logistic regression on whether the car
             ahead, the car behind, or anyone pitted this lap, plus a fresh
             safety car

2. The safety-car call (pitstrat.sc). When an SC or VSC comes out: does the
   driver take the cheap stop this lap or next?

The alarm threshold is not tuned for F1. It minimises a stated cost on 2025:
each missed stop costs C_MISS false-alarm laps. That is a choice, so the
report shows what other ratios would give.
"""

from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from pitstrat import sc
from pitstrat.build import HORIZON, PROCESSED
from pitstrat.features import FEATURES, STOP_KINDS, add_features, model_rows

LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=7,
)
N_ROUNDS = 600

# A missed stop costs as much as this many false-alarm laps. Read as: an
# alarm is cheap (a strategist glances at it, a viewer ignores it), but the
# point of the tool is not to be surprised by a stop. 4 keeps the alarm rate
# to a few per driver per race; the report shows 2 and 8 too.
C_MISS = 4.0
COST_RATIOS = [2.0, 4.0, 8.0]


# --- 3-lap model ----------------------------------------------------------


def _stint_x(d: pd.DataFrame) -> np.ndarray:
    prior = d["prior_stint_len"].fillna(d["prior_stint_len"].median())
    return np.column_stack([d["tyre_age"] - prior, d["must_stop"], d["laps_left"].clip(upper=30)])


def _follow_x(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [d["ahead_pitted"], d["behind_pitted"], d["field_pitted"].clip(upper=5), d["neutral_new"]]
    )


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict[str, np.ndarray], lgb.Booster]:
    y = train["y"].astype(int)
    preds = {"rate": np.full(len(test), y.mean())}
    for name, fx in (("stint", _stint_x), ("follow", _follow_x)):
        lr = LogisticRegression(max_iter=1000).fit(fx(train), y)
        preds[name] = lr.predict_proba(fx(test))[:, 1]
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(train[FEATURES], y), num_boost_round=N_ROUNDS)
    preds["model"] = booster.predict(test[FEATURES])
    return preds, booster


def prob_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
    }


def stop_lookback(d: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """One row per stop: its kind, the highest probability on the 3 laps
    before it, and on which of those laps the probability was highest."""
    d = d[["session_key", "driver_number", "lap_number", "pit_in", "stop_kind"]].copy()
    d["p"] = p
    g = d.groupby(["session_key", "driver_number"])["p"]
    prev = np.column_stack([g.shift(k).to_numpy() for k in range(1, HORIZON + 1)])
    stops = d[d["pit_in"].astype(bool)].copy()
    stops["prev"] = list(prev[d["pit_in"].astype(bool).to_numpy()])
    return stops


def alarm_stats(d: pd.DataFrame, p: np.ndarray, stops: pd.DataFrame, t: float) -> dict[str, float]:
    alarm = p >= t
    y = d["y"].to_numpy().astype(bool)
    prev = np.vstack(stops["prev"].to_numpy())
    hit = np.nan_to_num(prev, nan=0.0) >= t  # columns: 1, 2, 3 laps before
    called = hit.any(axis=1)
    # Laps of warning = earliest lap of the window that had an alarm.
    lead = np.where(hit[:, 2], 3, np.where(hit[:, 1], 2, np.where(hit[:, 0], 1, 0)))
    n_dr = d.groupby(["session_key", "driver_number"]).ngroups
    return {
        "stops_called": called.mean(),
        "laps_warning": lead[called].mean() if called.any() else 0.0,
        "alarm_precision": y[alarm].mean() if alarm.any() else 0.0,
        "alarms_per_driver_race": alarm.sum() / n_dr,
        "missed": int((~called).sum()),
        "false_alarms": int((alarm & ~y).sum()),
        "_called": called,
    }


def cost_threshold(d: pd.DataFrame, p: np.ndarray, c_miss: float) -> float:
    """Threshold minimising c_miss * missed stops + false-alarm laps."""
    stops = stop_lookback(d, p)
    best_t, best_c = 0.5, np.inf
    for t in np.linspace(0.02, 0.9, 89):
        s = alarm_stats(d, p, stops, t)
        c = c_miss * s["missed"] + s["false_alarms"]
        if c < best_c:
            best_t, best_c = float(t), c
    return best_t


def planned_mask(d: pd.DataFrame) -> np.ndarray:
    """Drop rows whose positive label comes from a stop nobody could see 3
    laps out (SC, weather, early). Negatives all stay."""
    return ~(d["y"].astype(bool) & (d["next_stop_kind"] != "planned")).to_numpy()


# --- report ---------------------------------------------------------------


def report_three_lap(df: pd.DataFrame, test_years, train_years, out: dict) -> pd.DataFrame:
    tune_train, tune = df[df["year"] <= 2024], df[df["year"] == 2025]
    pv, pv_booster = fit_predict(tune_train, tune)
    # Thresholds always come from 2025, never from the season being scored.
    thresholds = {r: cost_threshold(tune, pv["model"], r) for r in COST_RATIOS}
    base_thresholds = {name: cost_threshold(tune, pv[name], C_MISS) for name in ("stint", "follow")}

    if test_years == [2025]:
        test, preds, booster = tune, pv, pv_booster
    else:
        train, test = df[df["year"].isin(train_years)], df[df["year"].isin(test_years)]
        preds, booster = fit_predict(train, test)

    y = test["y"].to_numpy().astype(bool)
    pm = planned_mask(test)
    print(f"== 3-lap call: {test['session_key'].nunique()} races, {len(test):,} driver-laps, base rate {y.mean():.3f}")
    print(f"   threshold = {thresholds[C_MISS]:.2f} (chosen on 2025 at 1 missed stop = {C_MISS:g} false-alarm laps)\n")

    rows = {}
    stops_by = {}
    for name in ("rate", "stint", "follow", "model"):
        m = prob_metrics(y, preds[name])
        m["pr_auc_planned"] = average_precision_score(y[pm], preds[name][pm])
        if name != "rate":
            t = thresholds[C_MISS] if name == "model" else base_thresholds[name]
            stops = stop_lookback(test, preds[name])
            s = alarm_stats(test, preds[name], stops, t)
            stops_by[name] = pd.Series(s.pop("_called"), index=stops.index).groupby(stops["stop_kind"]).mean()
            m |= {k: v for k, v in s.items() if k not in ("missed", "false_alarms")}
        rows[name] = m
    table = pd.DataFrame(rows).T
    cols = ["pr_auc", "pr_auc_planned", "roc_auc", "brier", "stops_called", "laps_warning", "alarm_precision", "alarms_per_driver_race"]
    print(table[cols].round(3).to_string())

    stops = stop_lookback(test, preds["model"])
    kinds = stops["stop_kind"].value_counts()
    print("\nStops called, by kind of stop:")
    by = pd.DataFrame(stops_by).reindex(STOP_KINDS)
    by.insert(0, "stops", kinds.reindex(STOP_KINDS).fillna(0).astype(int))
    print(by.round(2).to_string())

    print("\nThe cost ratio is a choice; what the model's alarms look like at others:")
    cost_rows = {}
    for r in COST_RATIOS:
        s = alarm_stats(test, preds["model"], stops, thresholds[r])
        s.pop("_called")
        cost_rows[f"miss = {r:g} alarms"] = {"threshold": thresholds[r]} | s
    print(pd.DataFrame(cost_rows).T[["threshold", "stops_called", "laps_warning", "alarm_precision", "alarms_per_driver_race"]].round(3).to_string())

    imp = pd.Series(booster.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print("\nTop features (gain share):")
    print((imp / imp.sum()).head(8).round(3).to_string())

    out["three_lap"] = {
        "threshold": thresholds[C_MISS],
        "c_miss": C_MISS,
        "metrics": table.to_dict(orient="index"),
        "called_by_kind": by.to_dict(orient="index"),
        "cost_ratios": cost_rows,
    }
    return test.assign(p_model=preds["model"], p_stint=preds["stint"], p_follow=preds["follow"])


def report_sc(df: pd.DataFrame, test_years, train_years, out: dict) -> pd.DataFrame:
    ev = sc.decision_rows(df)
    train = ev[ev["year"].isin(train_years)]
    test = ev[ev["year"].isin(test_years)]
    preds = sc.fit_predict(train, test)
    y = test["boxed"].to_numpy().astype(bool)
    n_ev = test["deploy_id"].nunique()
    print(
        f"\n== Safety-car call: {n_ev} SC/VSC deployments, {len(test)} driver decisions, "
        f"{y.mean():.0%} boxed (train: {len(train)} decisions)\n"
    )
    rows = {}
    for name, p in preds.items():
        m = prob_metrics(y, p)
        m["accuracy@0.5"] = ((p >= 0.5) == y).mean()
        rows[name] = m
    table = pd.DataFrame(rows).T
    print(table.round(3).to_string())

    # Drivers under the same safety car decide together, so resample whole
    # deployments, not single decisions.
    rng = np.random.default_rng(7)
    ids = test["deploy_id"].to_numpy()
    groups = {g: np.flatnonzero(ids == g) for g in np.unique(ids)}
    keys = list(groups)
    diffs, model_ap = [], []
    for _ in range(2000):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        if 0 < y[idx].sum() < len(idx):
            a_m = average_precision_score(y[idx], preds["model"][idx])
            model_ap.append(a_m)
            diffs.append(a_m - average_precision_score(y[idx], preds["tyre_rule"][idx]))
    lo, hi = np.percentile(model_ap, [2.5, 97.5])
    dlo, dhi = np.percentile(diffs, [2.5, 97.5])
    print(f"  model PR-AUC 95% CI {lo:.3f}-{hi:.3f}; model minus tyre_rule {dlo:+.3f} to {dhi:+.3f} (bootstrap over deployments)")
    rows["model"]["pr_auc_ci"] = [lo, hi]
    rows["model"]["pr_auc_gain_vs_rule_ci"] = [dlo, dhi]
    for kind, label in ((1, "VSC"), (2, "SC")):
        mask = (test["sc_type"] == kind).to_numpy()
        if mask.sum() and 0 < y[mask].mean() < 1:
            print(
                f"  {label:<4} n={mask.sum():>4} boxed={y[mask].mean():.0%}  "
                + "  ".join(f"{k} pr_auc={average_precision_score(y[mask], p[mask]):.3f}" for k, p in preds.items() if k != "rate")
            )
    out["safety_car"] = {
        "deployments": n_ev,
        "decisions": int(len(test)),
        "boxed_rate": float(y.mean()),
        "metrics": table.to_dict(orient="index"),
        "model_pr_auc_ci95": [lo, hi],
        "model_minus_rule_pr_auc_ci95": [dlo, dhi],
    }
    return test.assign(p_box=preds["model"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="final run: train 2023-2025, score 2026")
    args = ap.parse_args()

    df = model_rows(add_features(pd.read_parquet(PROCESSED / "laps.parquet")))
    df.to_parquet(PROCESSED / "features.parquet", index=False)

    if args.test:
        train_years, test_years, tag = [2023, 2024, 2025], [2026], "test"
    else:
        train_years, test_years, tag = [2023, 2024], [2025], "tune"
    print(f"[{tag}] train {train_years[0]}-{train_years[-1]}, score {test_years[0]}\n")

    out: dict = {"split": tag}
    pred = report_three_lap(df, test_years, train_years, out)
    sc_pred = report_sc(df, test_years, train_years, out)

    (PROCESSED / f"results_{tag}.json").write_text(json.dumps(out, indent=2, default=float))
    pred.to_parquet(PROCESSED / f"pred_{tag}.parquet", index=False)
    sc_pred.to_parquet(PROCESSED / f"pred_sc_{tag}.parquet", index=False)


if __name__ == "__main__":
    main()
