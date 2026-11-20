"""給組員的起手腳本:try_features.py(新特徵有沒有幫助)、shap_frozen.py(凍結模型的 SHAP)。合成資料,不用下載。

真的有用的特徵要判「有幫助」、純雜訊要判「沒有幫助」;SHAP 加起來要等於模型的輸出;讀新特徵時常見的錯要擋下來。
要裝 `.[models]`(scikit-learn、lightgbm),沒裝就跳過。
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks" / "danny"))

import shap_frozen as sf  # noqa: E402
import try_features as tf  # noqa: E402
from margin_and_mars import Ensemble, lightgbm  # noqa: E402
from twrisk.splits import walk_forward  # noqa: E402


def _data(n_per_year=500, seed=0):
    """2019–2023 的假事件:凍結的 66 欄都是雜訊;good 跟標籤有關,noise 沒有。"""
    rng = np.random.default_rng(seed)
    date = pd.to_datetime(np.concatenate([rng.choice(pd.bdate_range(f"{yr}-01-02", f"{yr}-11-30"), n_per_year)
                                          for yr in range(2019, 2024)]))
    n = len(date)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"code": [str(1101 + i % 400) for i in range(n)], "date": date,
                       "y": pd.array(y, dtype="Int64"), "outcome": np.where(y == 1, "fell_first", "rose_first"),
                       "label_end": date + np.timedelta64(28, "D")})
    df = pd.concat([df, pd.DataFrame(rng.normal(size=(n, len(tf.BASE))), columns=tf.BASE)], axis=1)
    df["m_eligible"] = rng.integers(0, 2, n).astype(float)
    df["good"] = y + rng.normal(size=n)
    df["noise"] = rng.normal(size=n)
    return df


@pytest.fixture(scope="module")
def data():
    return _data()


# ---------------------------------------------------------------- try_features:判讀
def test_a_real_feature_passes_all_three_rules(data):
    res = tf.compare(data, ["good"], n_boot=50)
    assert [r["year"] for r in res["years"]] == [2021, 2022, 2023]
    assert res["checks"] == [True, True, True] and res["helps"]
    assert all(r["B"][0] > r["A"][0] + 0.1 for r in res["years"])
    assert abs(res["mean_p"]) < 0.03                       # 打亂之後就沒用了
    text = tf.report(res)
    assert "→ 有幫助" in text and text.count("✅") == 3


def test_noise_does_not_help(data):
    res = tf.compare(data, ["noise"], n_boot=50)
    assert not res["helps"]
    assert "→ 沒有幫助" in tf.report(res)


def test_arm_a_is_the_frozen_model(data):
    """A 的分數 = 凍結的 LightGBM(66 欄、種子 0/1/2)直接訓練出來的分數。"""
    from twrisk.evaluate import auroc
    res = tf.compare(data, ["noise"], n_boot=10)
    for (name, tr, va), r in zip(walk_forward(data), res["years"]):
        s = Ensemble(lightgbm, tf.BASE).fit(data[tr]).score(data[va])
        assert r["A"][0] == auroc(data.loc[va, "y"].astype(int), s)
        assert (r["n_train"], r["n_valid"]) == (tr.sum(), va.sum())


def test_shuffled_keeps_each_column_but_breaks_the_link(data):
    out = tf.shuffled(data, ["good", "noise"], seed=0)
    for c in ("good", "noise"):
        np.testing.assert_array_equal(np.sort(out[c]), np.sort(data[c]))
        assert not np.array_equal(out[c], data[c])
    pd.testing.assert_frame_equal(out.drop(columns=["good", "noise"]), data.drop(columns=["good", "noise"]))
    pd.testing.assert_frame_equal(out, tf.shuffled(data, ["good", "noise"], seed=0))
    assert not out["good"].equals(tf.shuffled(data, ["good", "noise"], seed=1)["good"])


# ---------------------------------------------------------------- try_features:讀新特徵
def _table():
    return pd.DataFrame({"code": ["2330", "0050", "1101"], "date": pd.to_datetime(["2021-03-02"] * 3),
                         "f1": [1.0, 2.0, np.nan], "flag": [True, False, True]})


def test_load_source_from_files_and_functions(tmp_path, monkeypatch):
    t = _table()
    t.to_parquet(tmp_path / "f.parquet")
    t.to_csv(tmp_path / "f.csv", index=False)
    (tmp_path / "my_feats.py").write_text(
        "import pandas as pd\n"
        "def feats(px):\n"
        "    return px[['code', 'date']].assign(f1=px['adj_close'] * 2)\n", encoding="utf-8")
    px = pd.DataFrame({"code": ["2330"], "date": pd.to_datetime(["2021-03-02"]), "adj_close": [600.0]})

    assert list(tf.load_source(str(tmp_path / "f.parquet"), px).columns) == ["code", "date", "f1", "flag"]
    from_csv = tf.load_source(str(tmp_path / "f.csv"), px)
    assert list(from_csv["code"]) == ["2330", "0050", "1101"]        # 0050 開頭的 0 不能掉
    assert tf.load_source(f"{tmp_path / 'my_feats.py'}:feats", px)["f1"].iloc[0] == 1200.0
    monkeypatch.syspath_prepend(str(tmp_path))
    assert tf.load_source("my_feats:feats", px)["f1"].iloc[0] == 1200.0
    with pytest.raises(ValueError, match="看不懂"):
        tf.load_source("my_feats", px)


def test_check_new_cleans_types():
    t = _table()
    t["code"] = [2330, 50, 1101]                                       # 數字的代號會轉成文字
    t["date"] = ["2021-03-02"] * 3                                     # 文字日期會轉成日期
    out, cols = tf.check_new(t, date_dtype="datetime64[ns]")
    assert cols == ["f1", "flag"]
    assert list(out["code"]) == ["2330", "50", "1101"] and out["date"].dtype == "datetime64[ns]"
    assert out["flag"].tolist() == [1.0, 0.0, 1.0]
    assert tf.check_new(_table(), cols=["f1"])[1] == ["f1"]


@pytest.mark.parametrize("bad,error,match", [
    (lambda t: t.drop(columns=["code"]), KeyError, "code"),
    (lambda t: pd.concat([t, t.iloc[[0]]]), ValueError, "重複"),
    (lambda t: t.rename(columns={"f1": "rsi_14"}), ValueError, "同名"),
    (lambda t: t.rename(columns={"f1": "y"}), ValueError, "同名"),
    (lambda t: t.assign(f1=["a", "b", "c"]), TypeError, "不是數字"),
    (lambda t: t[["code", "date"]], ValueError, "沒有別的欄位"),
])
def test_check_new_stops_common_mistakes(bad, error, match):
    with pytest.raises(error, match=match):
        tf.check_new(bad(_table()))


def test_coverage_counts_only_development_events(data):
    d = data.assign(late=np.where(data["date"].dt.year == 2023, np.nan, 1.0))
    d.loc[d.index[:5], "y"] = pd.NA                                     # 沒有標籤的不算
    cov = tf.coverage(d, ["late"])
    assert cov.loc["late", "有值"] == pytest.approx((d["late"].notna() & d["y"].notna()).sum() / d["y"].notna().sum())


# ---------------------------------------------------------------- shap_frozen
@pytest.fixture(scope="module")
def explained(data):
    return sf.explain(data)


def test_shap_adds_up_to_the_frozen_models_output(data, explained):
    shap = explained[[f"shap_{c}" for c in tf.BASE] + ["shap_base"]]
    assert len(explained) == sum(va.sum() for _, _, va in walk_forward(data))
    assert sorted(explained["year"].unique()) == [2021, 2022, 2023]
    for (name, tr, va) in walk_forward(data):
        model = Ensemble(lightgbm, tf.BASE).fit(data[tr])
        part = explained["year"] == int(name[-4:])
        np.testing.assert_allclose(explained.loc[part, "score"], model.score(data[va]))
        raw = np.mean([m.predict(data.loc[va, tf.BASE], raw_score=True) for m in model.models], axis=0)
        np.testing.assert_allclose(shap[part].sum(axis=1), raw, atol=1e-6)
        np.testing.assert_array_equal(explained.loc[part, tf.BASE].to_numpy(), data.loc[va, tf.BASE].to_numpy())


def test_feature_groups_cover_the_frozen_66():
    g = sf.feature_groups()
    assert list(g["feature"]) == tf.BASE
    assert g["group"].value_counts().to_dict() == {"日 K": 27, "週 K": 23, "融資融券": 10, "背離": 6}
    assert set(g.loc[g["group"] == "背離", "feature"]) == {"price_hh_20", "div_rsi_20", "div_macd_20", "div_kd_20",
                                                           "div_turnover_20", "bear_div_count"}


def test_importance_tables(explained):
    groups = sf.feature_groups()
    imp, grp = sf.importance(explained, groups)
    assert len(imp) == 66 and imp["rank"].min() == 1 and imp["mean_abs_shap"].is_monotonic_decreasing
    top = imp.index[0]
    assert imp.loc[top, "mean_abs_shap"] == pytest.approx(explained[f"shap_{top}"].abs().mean())
    feats = groups.loc[groups["group"] == "融資融券", "feature"]
    want = explained[[f"shap_{c}" for c in feats]].sum(axis=1).abs().mean()
    assert grp.loc["融資融券", "mean_abs_shap"] == pytest.approx(want)
    assert grp["n_features"].sum() == 66 and {"rank_2021", "rank_2022", "rank_2023"} <= set(imp.columns)


def test_market_return_needs_30_stocks():
    day1, day2 = pd.Timestamp("2021-03-02"), pd.Timestamp("2021-03-03")
    tech = pd.DataFrame({"date": [day1] * 40 + [day2] * 29, "ret_20": [0.1] * 20 + [0.3] * 20 + [0.5] * 29})
    m = sf.market_ret_20(tech)
    assert m[day1] == pytest.approx(0.2) and np.isnan(m[day2])


def test_group_labels():
    d = pd.DataFrame({"m_eligible": [1.0, 0.0, np.nan], "rise_5d": [0.15, 0.2, 0.31],
                      "mkt_ret_20": [0.01, -0.02, np.nan]})
    g = sf.add_groups(d)
    assert g["margin_group"].tolist() == ["可以融資", "不能融資", "沒有資料"]
    assert g["rise_group"].tolist() == ["15–20%", "20–30%", "30% 以上"]
    assert g["mkt_group"].tolist() == ["大盤漲", "大盤跌", "沒有資料"]
