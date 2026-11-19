"""Select one challenger using 2020–2023 only, then compare with the frozen 32."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import (CUTOFF, DEVELOPMENT, EVALUATION, EXTERNAL, FEATURES, FROZEN,
                     PUBLIC, RUN, CONFIGS, binary_metrics, dump, paired_intervals,
                     save_csv, sha, tree_proba)

BASE = FEATURES["legacy32"]["features"]
STRICT = FEATURES["selected20"]["features"]
ORIGINAL = FEATURES["original66"]["features"]
MARKET = ["market_median_ret5", "market_return_iqr1", "market_surge_share5"]
PATH = ["rally_acceleration_2v3", "rally_efficiency_5", "amount_concentration5"]
KEY = ["code", "date"]


def build_recipes(train, plan):
    blocks = plan["blocks"]
    recipes = {
        "selected32": BASE, "strict20": STRICT, "baseline66": ORIGINAL,
        "union32_20": list(dict.fromkeys(BASE + STRICT)),
        "intersection32_20": [c for c in BASE if c in STRICT],
        "all_prior90": [c for c in plan["study_features"] if c not in plan["new_features"]],
    }
    new = plan["new_features"]
    for name, columns in blocks.items():
        recipes[f"add_{name}"] = list(dict.fromkeys(BASE + columns))
    for i, c in enumerate(BASE):
        recipes[f"drop_{i:02d}"] = [n for n in BASE if n != c]
    for i, c in enumerate(plan["study_features"]):
        if c not in BASE:
            recipes[f"add_{i:03d}"] = BASE + [c]
    assert all(set(cols) <= set(train) for cols in recipes.values())
    assert all(len(set(cols)) == len(cols) for cols in recipes.values())
    return recipes


def make_folds(train):
    result = {}
    for year in DEVELOPMENT:
        cut = pd.Timestamp(year, 1, 1)
        tr = train.loc[train.date.lt(cut) & train.label_end.lt(cut)]
        va = train.loc[train.date.dt.year.eq(year)]
        assert tr.label_end.max() < cut and va.label_end.max() < CUTOFF
        result[year] = tr, va
    return result


def robust_table(folds, selected_ids, recipes):
    rows = []
    for recipe in selected_ids:
        for model in CONFIGS:
            for year, (tr, va) in folds.items():
                p = tree_proba(model, tr, va, recipes[recipe])[:, 1]
                rows.append(dict(recipe=recipe, model=model, year=year, features=len(recipes[recipe]),
                                 n_train=len(tr), n_eval=len(va), **binary_metrics(va.y, p, va.date)))
        print("Confirmation:", recipe, len(recipes[recipe]), flush=True)
    return pd.DataFrame(rows)


def predict_later():
    import json
    plan = json.loads((PUBLIC / "selection.json").read_text(encoding="utf-8"))
    assert plan["training_sha256"] == sha(EXTERNAL / "development_enriched.parquet")
    train = pd.read_parquet(EXTERNAL / "development_enriched.parquet")
    evaluation = pd.read_parquet(EXTERNAL / "test_features_enriched.parquet")
    assert "y" not in evaluation
    predictions = evaluation[KEY].copy()
    recipes = {"selected32": BASE, "challenger": plan["challenger_features"]}
    for name, cols in recipes.items():
        for model in CONFIGS:
            predictions[f"{model}_{name}"] = tree_proba(model, train, evaluation, cols)[:, 1]
    path = RUN / "selection_predictions_before_labels.parquet"
    predictions.to_parquet(path, index=False)
    dump(RUN / "selection_prediction_freeze.json", {"selection_sha256": sha(PUBLIC / "selection.json"),
                                                    "predictions_sha256": sha(path)})
    labels = pd.read_parquet(FROZEN / "test_labels.parquet")
    scored = predictions.merge(labels[KEY + ["y"]], on=KEY, validate="one_to_one").dropna(subset=["y"])
    assert len(scored) == 11796
    past_path = ROOT_PRIOR / "scored_predictions.parquet"
    if past_path.exists():
        past = pd.read_parquet(past_path).set_index(KEY)
        for model in CONFIGS:
            anterior = past.loc[pd.MultiIndex.from_frame(scored[KEY]), f"{model}__legacy32"]
            np.testing.assert_allclose(scored[f"{model}_selected32"], anterior, rtol=0, atol=1e-14)
    rows = []
    for year, group in scored.groupby(scored.date.dt.year):
        for model in CONFIGS:
            for recipe in recipes:
                rows.append(dict(year=year, model=model, recipe=recipe, n=len(group),
                                 **binary_metrics(group.y, group[f"{model}_{recipe}"], group.date)))
    save_csv(PUBLIC / "selection_followup.csv", rows)
    intervals = paired_intervals(scored, [(f"{m}_challenger", f"{m}_selected32") for m in CONFIGS],
                                 EVALUATION)
    save_csv(PUBLIC / "selection_intervals.csv", intervals)
    means = pd.DataFrame(rows).groupby(["model", "recipe"]).mean(numeric_only=True)
    interval = next(r for r in intervals if r["period"] == "all_years" and r["candidate"] == "xgboost_challenger")
    complete = next(r for r in intervals if r["period"] == "first_two" and r["candidate"] == "xgboost_challenger")
    lg = next(r for r in intervals if r["period"] == "all_years" and r["candidate"] == "lightgbm_challenger")
    promote = (plan["passes_dev_gate"] and interval["lo"] > 0 and complete["delta"] >= 0
               and lg["delta"] >= -.003)
    recommendation = {"model": "xgboost", "recipe": "challenger" if promote else "selected32",
                      "features": recipes["challenger" if promote else "selected32"],
                      "challenger_promoted": bool(promote),
                      "followup_xgboost_delta": interval, "followup_lightgbm_delta": lg,
                      "xgboost_complete_years_delta": complete}
    dump(PUBLIC / "recommendation.json", recommendation)
    scored.to_parquet(RUN / "selection_scored.parquet", index=False)
    print(means[["auroc", "ap", "within_date_auroc"]].to_string(), flush=True)


ROOT_PRIOR = RUN.parent / "model_comparison_v1"


def search():
    source = EXTERNAL / "development_enriched.parquet"
    train = pd.read_parquet(source)
    frozen = pd.read_parquet(FROZEN / "development.parquet")
    pd.testing.assert_frame_equal(train[list(frozen)], frozen, check_exact=True)
    assert len(train) == 14801 and train.label_end.lt(CUTOFF).all()
    original = FEATURES["original66"]["features"]
    import json
    historical = json.loads((PUBLIC.parent / "team/data/historical_feature_sets.json").read_text(encoding="utf-8"))
    old_new = [c for c in historical["universe90"]["features"] if c not in original]
    new = [c for c in train if c not in frozen and c != "external_latest_source_date"]
    assert len(old_new) == 24 and len(new) == 54, (len(old_new), len(new))
    blocks = {"paper": [c for c in new if c.startswith(("ichi_", "stoch_rsi", "cmf_", "ema_", "kang_"))],
              "chung_stats": [c for c in new if c.startswith("ch_") and not c.startswith("ch_db4")],
              "wavelet": [c for c in new if c.startswith("ch_db4")],
              "taiex": [c for c in new if c.startswith("ext_taiex")],
              "futures": [c for c in new if c.startswith("ext_tx_")],
              "pcr": [c for c in new if c.startswith(("ext_pcr_", "ext_option"))],
              "relative": [c for c in new if c.startswith("rel_")]}
    blocks["external"] = blocks["taiex"] + blocks["futures"] + blocks["pcr"]
    blocks["external_relative"] = blocks["external"] + blocks["relative"]
    plan = dict(training_sha256=sha(source), year_splits=DEVELOPMENT, cutoff=str(CUTOFF),
                study_features=list(dict.fromkeys(original + old_new + new)), new_features=new,
                blocks=blocks, models=CONFIGS, model_seeds=[0, 1, 2],
                screen="XGBoost seed0 across all 4 purged folds, seeded fixed additions, removals and group anchors",
                refinement="Top 3 single additions and removals, pair additions, pair removals, 3x3 swaps, and top-3 additions/removals",
                selection="Highest mean of XGBoost/LGB AUROC deltas for a new challenger passing: both mean deltas positive, each worst year >= -.01, each mean within-date AUC delta >= -.003; otherwise highest mean as exploratory",
                promotion="Positive paired XGB 95% interval lower bound on 3-period AUROC, nonnegative 2024–25 XGB gain, and LGB 3-period gain >= -.003; development gate required",
                observed_followup="2024–2026 previously inspected; promotion guard is a conservative decision rule, not a fresh test")
    dump(PUBLIC / "plan.json", plan)
    recipes = build_recipes(train, plan)
    folds = make_folds(train)
    screen_rows = []

    def screen(recipe):
        cols = recipes[recipe]
        aurocs = []
        for year, (tr, va) in folds.items():
            p = tree_proba("xgboost", tr, va, cols, seeds=(0,))[:, 1]
            auc = roc_auc_score(va.y.astype(int), p)
            aurocs.append(auc)
        return dict(recipe=recipe, features=len(cols), mean_auroc=float(np.mean(aurocs)),
                    worst_auroc=float(np.min(aurocs)), **{f"auroc_{y}": v for y, v in zip(folds, aurocs)})

    for i, recipe in enumerate(recipes, 1):
        screen_rows.append(screen(recipe))
        if i % 20 == 0:
            print("Screened", i, "recipes", flush=True)
    ranking = sorted(screen_rows, key=lambda r: (-r["mean_auroc"], r["features"], r["recipe"]))
    add = [r["recipe"] for r in ranking if r["recipe"].removeprefix("add_").isdigit()
           and r["recipe"].startswith("add_")][:3]
    drop = [r["recipe"] for r in ranking if r["recipe"].startswith("drop_")][:3]
    additions = [recipes[r][-1] for r in add]
    removals = [next(c for c in BASE if c not in recipes[r]) for r in drop]
    from itertools import combinations
    for i, cols in enumerate(combinations(additions, 2)):
        recipes[f"pair_add_{i}"] = BASE + list(cols)
    for i, cols in enumerate(combinations(removals, 2)):
        recipes[f"pair_drop_{i}"] = [c for c in BASE if c not in cols]
    for i, removed in enumerate(removals):
        for j, added in enumerate(additions):
            recipes[f"swap_{i}_{j}"] = [c for c in BASE if c != removed] + [added]
    recipes["trio_add"] = BASE + additions
    recipes["trio_drop"] = [c for c in BASE if c not in removals]
    screen_rows.extend(screen(r) for r in recipes if r.startswith(("pair_", "swap_", "trio_")))
    ranking = pd.DataFrame(screen_rows).sort_values(["mean_auroc", "features", "recipe"],
                                                   ascending=[False, True, True])
    save_csv(PUBLIC / "screen.csv", ranking)
    controls = ["selected32", "strict20", "baseline66"]
    shortlist = list(dict.fromkeys(controls + ranking.loc[~ranking.recipe.isin(controls)].head(10).recipe.tolist()))
    cv = robust_table(folds, shortlist, recipes)
    save_csv(PUBLIC / "development.csv", cv)
    reference = cv.loc[cv.recipe.eq("selected32")].set_index(["model", "year"])
    summary = []
    for recipe in shortlist:
        comparison = cv.loc[cv.recipe.eq(recipe)].set_index(["model", "year"])
        delta = comparison[["auroc", "within_date_auroc"]] - reference[["auroc", "within_date_auroc"]]
        group = delta.groupby(level=0)
        avg = group.mean()
        worst = group.min()
        gate = bool(avg.auroc.gt(0).all() and worst.auroc.ge(-.01).all()
                    and avg.within_date_auroc.ge(-.003).all())
        summary.append({"recipe": recipe, "features": len(recipes[recipe]), "passes_dev_gate": gate,
                        "averaged_model_auc_delta": float(avg.auroc.mean()),
                        "xgb_auroc": float(comparison.loc["xgboost", "auroc"].mean()),
                        "lgb_auroc": float(comparison.loc["lightgbm", "auroc"].mean()),
                        "xgb_min_delta": float(worst.loc["xgboost", "auroc"]),
                        "lgb_min_delta": float(worst.loc["lightgbm", "auroc"]),
                        "xgb_within_date_delta": float(avg.loc["xgboost", "within_date_auroc"]),
                        "lgb_within_date_delta": float(avg.loc["lightgbm", "within_date_auroc"])})
    summary = pd.DataFrame(summary).sort_values(["passes_dev_gate", "averaged_model_auc_delta", "features"],
                                               ascending=[False, False, True])
    save_csv(PUBLIC / "development_summary.csv", summary)
    chosen = summary.loc[~summary.recipe.isin(controls)].iloc[0].to_dict()
    chosen.update(challenger_features=recipes[chosen["recipe"]], training_sha256=sha(source),
                  plan_sha256=sha(PUBLIC / "plan.json"), screening_recipes=len(recipes),
                  confirmed_recipes=len(shortlist), frozen_before_reading_2024_2026_labels=True)
    dump(PUBLIC / "selection.json", chosen)
    dump(PUBLIC / "recipes.json", recipes)
    print(chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--followup-only", action="store_true")
    args = parser.parse_args()
    if not args.followup_only:
        search()
    predict_later()
