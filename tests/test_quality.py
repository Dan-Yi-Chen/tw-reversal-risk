"""品質檢查(twdata doctor)的測試:新鮮度的研究截止日、來源混用、下市股的計數、
單位一致性、前值填充、還原後的跳空。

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
def _mixed(tpex_fill_volume=None):
    return pd.DataFrame({"date": pd.to_datetime(["2026-09-22"] * 4), "code": ["6488", "4415", "2330", "1583"],
                         "market": ["TPEX", "TPEX", "TWSE", "TWSE"], "source": ["finmind", "twse", "finmind", "twse"],
                         "volume_shares": pd.array([5000, tpex_fill_volume, 9000, 1000], dtype="Int64")})


def test_source_mixing_reports_the_latest_cross_check(home):
    meta = home / "_meta"
    meta.mkdir()
    (meta / quality.CROSS_CHECK).write_text(json.dumps({
        "overlap": 3378273,
        "fields": {c: {"same": 1.0, "diff_gt_0.1pct": 0.0} for c in ("open", "high", "low", "close")},
        "volume_by_market": {"TWSE": {"rows": 1861132, "same": 1.0}, "TPEX": {"rows": 1517141, "same": 0.1037}},
    }), encoding="utf-8")
    r = quality.check_source_mixing(_mixed())
    assert r["status"] == OK
    assert "3,378,273" in r["msg"] and "10.37%" in r["msg"] and "38,038" not in r["msg"]


def test_source_mixing_without_cross_check_gives_no_stale_numbers(home):
    msg = quality.check_source_mixing(_mixed())["msg"]
    assert "38,038" not in msg and "267" not in msg


def test_exchange_filled_listed_volume_is_the_same_definition(home):
    """上市的交易所補列量能照留(兩邊口徑相同),上櫃的留空 → 只有一種口徑。"""
    r = quality.check_source_mixing(_mixed())
    assert r["status"] == OK and "證交所直連補 1 列" in r["msg"] and "櫃買直連補 1 列" in r["msg"]


def test_otc_volume_from_the_exchange_is_mixing(home):
    """櫃買只算一般交易整股:補進來的列還帶著量能,就是兩種口徑混在同一欄。"""
    r = quality.check_source_mixing(_mixed(tpex_fill_volume=2000))
    assert r["status"] == WARN and "4415" in r["detail"]["code"].tolist()


# ---------------------------------------------------------------- 覆蓋率
def test_delisted_count_only_counts_stocks_in_the_panel():
    px = pd.DataFrame({"date": pd.to_datetime(["2026-09-22"] * 2), "code": ["2330", "6806"]})
    uni = pd.DataFrame({"code": ["2330", "6806", "9999"], "is_listed_now": [True, False, False]})
    assert "其中 1 檔已不在交易所名冊" in quality.check_coverage(px, uni)["msg"]   # 9999 只在名冊、面板沒有


# ---------------------------------------------------------------- 單位一致性
def _day(vwap, n=1, low=10.0, high=11.0):
    return pd.DataFrame({"date": pd.bdate_range("2026-09-01", periods=n), "code": "1516",
                         "low": low, "high": high, "close": high,
                         "volume_shares": pd.array([1000] * n, dtype="Int64"),
                         "turnover_twd": pd.array([round(vwap * 1000)] * n, dtype="Int64")})


def test_offbook_trades_are_not_a_unit_error():
    """均價只偏離 0.8~1.2 倍:成交量含盤外成交,不是單位錯。"""
    px = pd.concat([_day(10.5, n=200), _day(9.0)], ignore_index=True)
    r = quality.check_unit_consistency(px)
    assert r["status"] == OK and "盤外成交" in r["msg"]


def test_a_few_thousandfold_rows_still_warn():
    px = pd.concat([_day(10.5, n=200), _day(10500.0)], ignore_index=True)
    assert quality.check_unit_consistency(px)["status"] == WARN


# ---------------------------------------------------------------- 前值填充
def _thin(confirmed):
    n = 5
    return pd.DataFrame({"date": pd.bdate_range("2019-01-08", periods=n), "code": "2924", "close": 35.3,
                         "volume_shares": pd.array([2000] * n, dtype="Int64"),
                         "exch_confirmed": pd.array([confirmed] * n, dtype="boolean")})


def test_thin_trading_confirmed_by_the_exchange_is_not_a_fill():
    r = quality.check_stale_fill(_thin(True))
    assert r["status"] == OK and "交易所" in r["msg"]


def test_repeats_the_exchange_does_not_confirm_are_a_fill():
    assert quality.check_stale_fill(_thin(False))["status"] == WARN
    assert quality.check_stale_fill(_thin(True).drop(columns="exch_confirmed"))["status"] == WARN


# ---------------------------------------------------------------- 還原後的跳空
def _path(code, closes, start="2026-01-05", days=None):
    dates = pd.bdate_range(start, periods=len(closes)) if days is None else pd.to_datetime(days)
    return pd.DataFrame({"date": dates, "code": code, "close": closes, "adj_close": closes})


def _calendar(n=12):
    return _path("0000", [100.0] * n)                      # 每天都有成交的股票 = 交易日曆


def test_move_beyond_the_limit_is_flagged():
    r = quality.check_unexplained_gaps(pd.concat([_calendar(), _path("2330", [100, 101, 113, 113])]))
    assert r["status"] == WARN and r["detail"]["code"].tolist() == ["2330"]


def test_a_move_across_no_trade_days_can_be_larger():
    """隔 2 個交易日最多 1.1² − 1 = 21%:沒成交的日子參考價照樣在動。"""
    days = pd.bdate_range("2026-01-05", periods=5)[[0, 1, 3, 4]]
    r = quality.check_unexplained_gaps(pd.concat([_calendar(), _path("4415", [10, 10, 11.9, 11.9], days=days)]))
    assert r["status"] == OK


def test_first_five_days_after_listing_have_no_limit():
    new = _path("7825", [91.0, 119.5, 150.0, 140.0, 120.0, 121.0], start="2026-01-07")
    assert quality.check_unexplained_gaps(pd.concat([_calendar(), new]))["status"] == OK
    late = _path("7825", [91.0, 92.0, 92.0, 92.0, 92.0, 92.0, 120.0], start="2026-01-07")    # 第 6 天就有限制了
    assert quality.check_unexplained_gaps(pd.concat([_calendar(), late]))["status"] == WARN


def test_gap_check_needs_adjusted_prices():
    assert quality.check_unexplained_gaps(_calendar().drop(columns="adj_close"))["status"] == WARN


def test_cash_capital_increase_ex_day_can_fall_to_the_theoretical_limit():
    """正達 2026-07-17:前收 93.5、理論除權價 86.68,跌停 78.10 從理論價算 —— 收 79.6(−14.9%)是合法的。"""
    px = pd.concat([_calendar(), _path("3149", [92.0, 92.3, 92.5, 93.0, 93.5, 79.6])])           # 第 6 天 01-12 除權
    ev = pd.DataFrame({"code": ["3149"], "ex_date": pd.to_datetime(["2026-01-12"]), "pre_close": [93.5],
                       "ref_price": [93.5], "ref_theoretical": [86.68], "factor": [1.0]})
    assert quality.check_unexplained_gaps(px)["status"] == WARN               # 不知道是現金增資就是跳空
    r = quality.check_unexplained_gaps(px, ev)
    assert r["status"] == OK and "現金增資除權日的稀釋 1 筆" in r["msg"]


# ---------------------------------------------------------------- 舊版資料包
def test_outdated_package_is_named():
    """匯入到舊資料包時,doctor 要直接說「換新的資料包」,不要只丟幾個看不懂的 WARN。"""
    ev_old = pd.DataFrame({"code": ["2330"], "ex_date": pd.to_datetime(["2026-07-01"]), "factor": [0.99]})
    px_old = pd.DataFrame(columns=["date", "code", "close", "listed"])
    assert quality.outdated_columns(px_old, ev_old) == ["prices.exch_confirmed", "corp_actions.ref_theoretical"]
    px_new = pd.DataFrame(columns=["date", "code", "close", "listed", "exch_confirmed"])
    assert quality.outdated_columns(px_new, ev_old.assign(ref_theoretical=1.0)) == []
