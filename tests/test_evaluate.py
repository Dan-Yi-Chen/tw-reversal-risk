"""評估工具的測試:指標算得對、信賴區間按日期重抽、基準線只用訓練期決定方向、不碰測試期。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twrisk import evaluate as E


def test_auroc_known_values():
    assert E.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert E.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert E.auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5        # 同分算一半
    assert E.auroc([0, 1, 1, 0], [0.1, 0.4, 0.35, 0.8]) == 0.5
    assert np.isnan(E.auroc([1, 1], [0.2, 0.3]))                       # 只有一類


def test_average_precision():
    assert E.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 + 2 / 3) / 2)
    assert E.average_precision([1, 0, 0, 1], [0.5] * 4) == pytest.approx(0.5)   # 全部同分 = 正類比例


def test_macro_auroc_averages_one_vs_rest():
    y = np.array([0, 1, 2, 0, 1, 2])
    perfect = np.eye(3)[y]
    assert E.macro_auroc(y, perfect) == 1.0


def test_bootstrap_resamples_whole_days():
    """同一天的事件結果完全一樣時,按日期重抽的區間要比按事件重抽寬。"""
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2021-01-04", periods=40)
    dates = np.repeat(days, 10)
    day_y = rng.integers(0, 2, len(days))
    y = np.repeat(day_y, 10)
    score = np.repeat(day_y * 0.2 + rng.random(len(days)), 10)
    lo, hi = E.bootstrap_ci(y, score, dates, n_boot=300)
    lo_i, hi_i = E.bootstrap_ci(y, score, np.arange(len(y)), n_boot=300)   # 每一列當成不同一天
    assert lo <= E.auroc(y, score) <= hi
    assert hi - lo > hi_i - lo_i


def _toy(n_per_year=300, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for yr in range(2019, 2024):
        dates = pd.bdate_range(f"{yr}-01-02", f"{yr}-11-30")
        d = pd.to_datetime(rng.choice(dates.to_numpy(), n_per_year))
        rise = rng.normal(0.25, 0.05, n_per_year)
        y = (rng.random(n_per_year) < 1 / (1 + np.exp(-signal * (rise - 0.25) / 0.05))).astype(int)
        rows.append(pd.DataFrame({"code": [f"{i:04d}" for i in range(n_per_year)], "date": d,
                                  "rise_5d": rise, "first_drop": -rng.random(n_per_year) * 0.05, "y": y}))
    df = pd.concat(rows, ignore_index=True).drop_duplicates(["code", "date"]).reset_index(drop=True)
    df["label_end"] = df["date"] + np.timedelta64(28, "D")
    ev = df[["code", "date", "rise_5d", "first_drop"]]
    lab = df[["code", "date", "y", "label_end"]].assign(y=lambda x: x["y"].astype("Int64"))
    return ev, lab


def test_baselines_find_the_signal_and_stay_in_development_years():
    ev, lab = _toy()
    t = E.feature_free_baselines(ev, lab, n_boot=50)
    assert set(t["fold"].str[-4:]) == {"2021", "2022", "2023"}
    s = E.summary(t)
    assert s.loc["rise_5d", "mean"] > 0.6                       # 有訊號的規則看得出來
    assert abs(s.loc["shuffled", "mean"] - 0.5) < 0.06          # 隨機分數在 0.5 附近
    assert s.loc["majority", "mean"] == 0.5
    assert t.loc[t["baseline"] == "majority", "accuracy"].notna().all()


def test_rule_direction_comes_from_training_years_only():
    """訊號方向反過來時,規則要自己翻過來(方向在訓練期決定),AUROC 仍然 > 0.5。"""
    ev, lab = _toy(signal=-1.0)
    s = E.summary(E.feature_free_baselines(ev, lab, n_boot=0))
    assert s.loc["rise_5d", "mean"] > 0.6


def test_three_class_labels_use_one_vs_rest():
    ev, lab = _toy()
    lab = lab.assign(y=np.where(lab["y"] == 1, 1, np.where(np.arange(len(lab)) % 10 == 0, 2, 0)))
    s = E.summary(E.feature_free_baselines(ev, lab, n_boot=0))
    assert s.loc["majority", "mean"] == 0.5 and s.loc["rise_5d", "mean"] > 0.5
