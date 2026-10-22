"""品質檢查(twdata doctor)的測試:新鮮度的研究截止日、來源混用的數字、下市股的計數。

專題用的是固定在某一天的資料。新鮮度拿今天比的話,一個月後跑永遠是 FAIL,
組員就會照提示「先不要拿去分析」—— 而資料其實完全正確。這裡確保截止日用對,
也確保它不會在資料被換掉之後還繼續替舊資料背書。
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from twdata import config as C
from twdata import quality, share
from twdata.quality import FAIL, OK, WARN


def quiet(*a, **k):
    pass


def _px(last_day, n=10):
    dates = pd.bdate_range(end=last_day, periods=n)
    return pd.DataFrame({"date": dates, "code": "2330", "close": 100.0})


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home" / "tidy"
    d.mkdir(parents=True)
    pd.DataFrame({
        "date": pd.to_datetime(["2026-09-21", "2026-09-22"]), "code": ["2330", "2330"],
        "close": [1500.0, 1510.0], "volume_shares": pd.array([100, 200], dtype="Int64"),
    }).to_parquet(d / "prices_2026.parquet", index=False)
    monkeypatch.setattr(C, "TIDY", d)
    return d.parent


# ---------------------------------------------------------------- 新鮮度
def test_freshness_against_cutoff_is_ok_even_a_month_later():
    r = quality.check_freshness(_px("2026-09-22"), as_of="2026-09-22")
    assert r["status"] == OK and "研究截止日 2026-09-22" in r["msg"]


def test_freshness_without_cutoff_still_compares_with_today():
    assert quality.check_freshness(_px("2020-01-02"))["status"] == FAIL


def test_freshness_fails_when_data_stops_short_of_cutoff():
    r = quality.check_freshness(_px("2026-09-01"), as_of="2026-09-22")
    assert r["status"] == FAIL and "少了" in r["msg"]


def test_freshness_small_gap_to_cutoff_is_a_warning():
    assert quality.check_freshness(_px("2026-09-16"), as_of="2026-09-22")["status"] == WARN   # 差 4 個工作日


def test_explicit_cutoff_wins(home):
    assert quality.research_cutoff("2026-09-22", log=quiet) == pd.Timestamp("2026-09-22")
    assert quality.research_cutoff("today", log=quiet) is None


def test_imported_package_sets_the_cutoff(home):
    meta = home / "_meta"
    meta.mkdir()
    (meta / quality.SNAPSHOT).write_text(json.dumps(
        {"package": "pkg.zip", "fingerprint": share.fingerprint(), "data_last_date": "2026-09-22"}), encoding="utf-8")
    assert quality.research_cutoff(None, log=quiet) == pd.Timestamp("2026-09-22")


def test_snapshot_is_ignored_once_the_data_changes(home):
    """自己抓了新資料或重新 build 之後,資料包的截止日就不能再替這份資料背書。"""
    meta = home / "_meta"
    meta.mkdir()
    (meta / quality.SNAPSHOT).write_text(json.dumps(
        {"package": "pkg.zip", "fingerprint": "000000000000", "data_last_date": "2026-09-22"}), encoding="utf-8")
    assert quality.research_cutoff(None, log=quiet) is None


def test_import_records_the_snapshot(home, tmp_path, monkeypatch):
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    fp = share.import_package(z, log=quiet)
    snap = json.loads((teammate.parent / "_meta" / quality.SNAPSHOT).read_text(encoding="utf-8"))
    assert snap["fingerprint"] == fp and snap["data_last_date"] == "2026-09-22"
    assert quality.research_cutoff(None, log=quiet) == pd.Timestamp("2026-09-22")


# ---------------------------------------------------------------- 來源混用
def _mixed():
    return pd.DataFrame({"market": ["TPEX", "TPEX", "TWSE"], "source": ["finmind", "twse", "finmind"]})


def test_source_mixing_reports_the_latest_cross_check(home):
    meta = home / "_meta"
    meta.mkdir()
    (meta / quality.CROSS_CHECK).write_text(json.dumps({
        "overlap": 3378273,
        "fields": {c: {"same": 1.0, "diff_gt_0.1pct": 0.0} for c in ("open", "high", "low", "close")},
        "volume_by_market": {"TWSE": {"rows": 1861132, "same": 1.0}, "TPEX": {"rows": 1517141, "same": 0.1037}},
    }), encoding="utf-8")
    msg = quality.check_source_mixing(_mixed())["msg"]
    assert "3,378,273" in msg and "10.37%" in msg and "38,038" not in msg


def test_source_mixing_without_cross_check_gives_no_stale_numbers(home):
    msg = quality.check_source_mixing(_mixed())["msg"]
    assert "38,038" not in msg and "267" not in msg and "[交叉比對]" in msg


# ---------------------------------------------------------------- 覆蓋率
def test_delisted_count_only_counts_stocks_in_the_panel():
    px = pd.DataFrame({"date": pd.to_datetime(["2026-09-22"] * 2), "code": ["2330", "6806"]})
    uni = pd.DataFrame({"code": ["2330", "6806", "9999"], "is_listed_now": [True, False, False]})
    assert "其中 1 檔已不在交易所名冊" in quality.check_coverage(px, uni)["msg"]   # 9999 只在名冊、面板沒有
