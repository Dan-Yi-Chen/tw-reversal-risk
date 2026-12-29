"""Report §5.x (P310): remove the 30 margin-family inputs from the 225-input XGBoost, validation years 2019-2023.

The final report's P310 needs the 2019 and 2020 values of this ablation. Brian's frozen run
(notebooks/brian/sota_review/presentation_xgb225) only has it for 2021-2023, so this script reruns the same
ablation for all five validation years with Brian's code path:
  data      the first half of analyse_xgb.load(), copied below (33,999 labelled events, data package e0d7b104ee98);
            copied because importing analyse_xgb needs catboost, which this check does not use
  folds     walk_forward, validation years 2019-2023, purged
  model     experiment_core.fit_model    (XGBoost 300 trees, depth 4, seeds 0/1/2 averaged, n_jobs=2)
  inputs    225, and 195 = 225 minus the 30 margin-family inputs (levels, _d5, _a5)
  interval  experiment_core.draws        (20-trading-day blocks within each year, 1,000 resamples, seed 20261120)

Self-checks (the run stops if one fails):
  - 2021-2023 differences and intervals equal ablation_intervals.csv (no_margin195);
  - 2019 and 2020 main AUROC equal earlier_year_validation.csv (XGBoost).

Run from the repo root (about 2 minutes once features are cached; the first run builds them).
Needs xgboost, scikit-learn, pandas and the repo's src (no catboost):
  set TWDATA_HOME=<data package folder, the one with tidy/ and raw/>
  python -B notebooks/report_checks/p310_margin_2019_2020.py
Output: notebooks/report_checks/p310_margin_2019_2020.csv
Brian's files are only read. The feature source is pinned to his frozen copy, as in his README.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BRIAN = REPO / "notebooks/brian/sota_review/presentation_xgb225"
os.environ.setdefault("TWR_SOURCE", str(BRIAN / "sources/feature_source_7ccd418"))
os.environ.setdefault("XGB225_RUN_DIR", str(REPO / "data/report_checks/xgb225_run"))
Path(os.environ["XGB225_RUN_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BRIAN))

import experiment_core as c     # noqa: E402  (Brian's code; read only)
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from twrisk.features import MARGIN_FEATURES  # noqa: E402
from twrisk.labels import MAIN, find_events, make_labels  # noqa: E402
from twrisk.splits import final_split, walk_forward  # noqa: E402

KEY, COLS, RUN = c.KEY, list(c.COLS225), c.RUN
YEARS = (2019, 2020, 2021, 2022, 2023)
OUT = HERE / "p310_margin_2019_2020.csv"


def load():
    """Same rows and order as analyse_xgb.load() (the columns this check needs)."""
    px = c.load_prices(end=c.END, adjust=True, with_margin=True)
    ev = find_events(px)
    lab = make_labels(px, MAIN, at=ev, include_holdout=True).dropna(subset=["y"])
    path = RUN / "features.parquet"
    if not path.exists():
        c.build_features(px, c.load_market(end=c.END), ev[KEY]).to_parquet(path, index=False)
    data = (lab.merge(pd.read_parquet(path), on=KEY, validate="one_to_one")
            .merge(ev[KEY + ["first_drop"]], on=KEY, validate="one_to_one"))
    tr, te = final_split(data)
    assert len(data) == 33999 and tr.sum() == 21259 and te.sum() == 12501
    return data


def main():
    assert c.fingerprint() == c.FP, "data package is not e0d7b104ee98"
    data = load()
    margin = [x for x in COLS if (x[:-3] if x.endswith(("_d5", "_a5")) else x) in MARGIN_FEATURES]
    no_margin = [x for x in COLS if x not in margin]
    assert len(COLS) == 225 and len(margin) == 30 and len(no_margin) == 195

    frames = {}
    folds = {int(n[-4:]): (data.loc[tr], data.loc[va]) for n, tr, va in walk_forward(data, valid_years=YEARS)}
    for year, (train, valid) in folds.items():
        g = valid[KEY + ["y"]].reset_index(drop=True)
        for arm, cols in (("main", COLS), ("no_margin", no_margin)):
            path = RUN / f"p310_{arm}_{year}.parquet"
            if path.exists():
                q = pd.read_parquet(path)
                assert q[KEY].equals(g[KEY])
                g[arm] = q.score.to_numpy()
            else:
                g[arm] = c.fit_model(train, valid, cols)
                g[KEY + [arm]].rename(columns={arm: "score"}).to_parquet(path, index=False)
        frames[year] = g
        print(year, "train", len(train), "valid", len(valid), "main", round(roc_auc_score(g.y, g.main), 5),
              "no margin", round(roc_auc_score(g.y, g.no_margin), 5), flush=True)

    cal = pd.DatetimeIndex(c.load_market("TAIEX", end=c.END).date).sort_values()
    draws = {}
    for year, g in frames.items():
        y, m, n = g.y.to_numpy(int), g.main.to_numpy(), g.no_margin.to_numpy()
        draws[year] = np.array([roc_auc_score(y[ix], n[ix]) - roc_auc_score(y[ix], m[ix])
                                for ix in c.draws(g.assign(date=pd.to_datetime(g.date)), cal, 20)])

    rows = []
    for year, g in frames.items():
        lo, hi = np.quantile(draws[year], [.025, .975])
        rows.append({"period": str(year), "events": len(g), "auroc_225": roc_auc_score(g.y, g.main),
                     "auroc_195_no_margin": roc_auc_score(g.y, g.no_margin),
                     "diff_195_minus_225": roc_auc_score(g.y, g.no_margin) - roc_auc_score(g.y, g.main),
                     "lo": lo, "hi": hi})
    t = pd.DataFrame(rows).set_index("period")
    for years in ((2019, 2020), (2021, 2022, 2023), YEARS):
        lo, hi = np.quantile(np.mean([draws[y] for y in years], axis=0), [.025, .975])
        rows.append({"period": "mean" + "-".join(map(str, years)), "events": sum(len(frames[y]) for y in years),
                     "diff_195_minus_225": t.loc[[str(y) for y in years], "diff_195_minus_225"].mean(),
                     "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)

    # self-checks against Brian's frozen outputs
    ref = pd.read_csv(BRIAN / "ablation_intervals.csv").query("arm == 'no_margin195'").set_index("period")
    mine = out.set_index("period").rename(index={"mean2021-2022-2023": "mean2021-2023"})
    for p in ("2021", "2022", "2023", "mean2021-2023"):
        assert np.allclose(mine.loc[p, ["diff_195_minus_225", "lo", "hi"]].to_numpy(float),
                           ref.loc[p, ["estimate", "lo", "hi"]].to_numpy(float), atol=1e-12), p
    early = pd.read_csv(BRIAN / "earlier_year_validation.csv").query("model == 'XGBoost'").set_index("year")
    for y in (2019, 2020):
        assert abs(t.loc[str(y), "auroc_225"] - early.loc[y, "auroc"]) < 1e-12, y
    print("self-checks passed: 2021-2023 equal ablation_intervals.csv, 2019-2020 main AUROC equal earlier_year_validation.csv")

    out.to_csv(OUT, index=False, float_format="%.6f")
    print(out.round(4).to_string(index=False))
    print("saved", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
