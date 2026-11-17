"""還原事件表:除權息用減除股利參考價、減資與面額變更也要還原、快取要等期間結束才定案。"""
from __future__ import annotations

import datetime as dt

import pytest

from twdata import config as C
from twdata import corporate_actions as ca
from twdata.net import save_gz_json


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_CORP", tmp_path)
    monkeypatch.setattr(ca, "MANUAL_EVENTS", ())          # 其他測試只看官方表;手動事件另外測
    return tmp_path


def _dividends(raw, rows, v=ca.RAW_VERSION):
    save_gz_json(raw / "twse_2021-04.json.gz", {"market": "TWSE", "month": "2021-04", "until": "2021-04-30",
                                                "fetched": "2026-10-22", "v": v, "n_rows": len(rows), "rows": rows})


def _capital(raw, kind, rows):
    slug = ca._CAPITAL_SLUG[kind]
    save_gz_json(raw / f"capital_tpex_{slug}_2019.json.gz", {"market": "TPEX", "kind": kind, "year": 2019,
                                                             "until": "2019-12-31", "fetched": "2026-10-22",
                                                             "v": ca.RAW_VERSION, "n_rows": len(rows), "rows": rows})


def test_cash_capital_increase_is_not_adjusted(raw):
    """1475 業旺 2021-04-15:除權息參考價 44.06 是現金增資的理論值,交易所開盤基準仍是前收 47.15。"""
    _dividends(raw, [
        {"ex_date": "110年04月15日", "code": "1475", "pre_close": "47.15", "ref_theoretical": "44.06",
         "ref_price": "47.15", "open_base": "47.15", "kind": "權"},
        {"ex_date": "110年04月07日", "code": "2108", "pre_close": "122.00", "ref_theoretical": "118.00",
         "ref_price": "118.00", "open_base": "118.00", "kind": "息"},
    ])
    ev = ca.build_events().set_index("code")
    assert ev.loc["1475", "factor"] == pytest.approx(1.0)
    assert ev.loc["1475", "ref_theoretical"] == pytest.approx(44.06)
    assert ev.loc["2108", "factor"] == pytest.approx(118 / 122)


def test_factor_is_checked_against_the_exchange_opening_base(raw):
    """大比例配股的因子可以很小(5314 世紀 0.24),只要對得上交易所的開盤基準就是真的;對不上的才丟。"""
    _dividends(raw, [
        {"ex_date": "115/08/14", "code": "5314", "pre_close": "61.30", "ref_theoretical": "14.75",
         "ref_price": "14.75", "open_base": "14.75", "kind": "除權"},
        {"ex_date": "115/08/14", "code": "9999", "pre_close": "50.00", "ref_theoretical": "45.00",
         "ref_price": "45.00", "open_base": "50.00", "kind": "除息"},
    ])
    ev = ca.build_events()
    assert ev["code"].tolist() == ["5314"] and ev["factor"].iloc[0] == pytest.approx(14.75 / 61.30)


def test_capital_reduction_and_par_value_change_are_events(raw):
    _capital(raw, "減資", [{"ex_date": "1080102", "code": "3520", "pre_close": "5.53", "ref_price": "10.54"}])
    _capital(raw, "面額變更", [{"ex_date": "1080909", "code": "6548", "pre_close": "312.00", "ref_price": "31.20"}])
    ev = ca.build_events().set_index("code")
    assert ev.loc["3520", "kind"] == "減資" and ev.loc["3520", "factor"] == pytest.approx(10.54 / 5.53)
    assert ev.loc["6548", "kind"] == "面額變更" and ev.loc["6548", "factor"] == pytest.approx(0.1)
    assert str(ev.loc["3520", "ex_date"].date()) == "2019-01-02"


def test_manual_event_fills_a_gap_but_official_tables_win(raw, monkeypatch):
    """8101 華冠 2024-11-19:三張官方表都沒有 → 用證交所價格表核對過的手動事件(1.90 → 9.50,5 倍);
    官方表之後有同一檔同一天的事件時,用官方的,不重複、也不相乘。"""
    monkeypatch.setattr(ca, "MANUAL_EVENTS", (dict(code="8101", ex_date="2024-11-19", pre_close=1.90, ref_price=9.50,
                                                  kind="減資(手動)", market="TWSE", evidence="測試"),))
    ev = ca.build_events().set_index("code")
    assert ev.loc["8101", "factor"] == pytest.approx(5.0) and ev.loc["8101", "kind"] == "減資(手動)"
    assert str(ev.loc["8101", "ex_date"].date()) == "2024-11-19"
    _capital(raw, "減資", [{"ex_date": "1131119", "code": "8101", "pre_close": "1.90", "ref_price": "9.40"}])
    ev = ca.build_events()
    assert (ev["code"] == "8101").sum() == 1
    assert ev.set_index("code").loc["8101", "kind"] == "減資"
    assert ev.set_index("code").loc["8101", "factor"] == pytest.approx(9.40 / 1.90)


def test_every_manual_event_has_evidence():
    for r in ca.MANUAL_EVENTS:
        assert len(r.get("evidence", "")) > 20, r
        assert 0.01 <= r["ref_price"] / r["pre_close"] <= 100, r


def test_old_dividend_files_must_be_refetched(raw):
    _dividends(raw, [{"ex_date": "110年04月15日", "code": "1475", "pre_close": "47.15", "ref_price": "44.06",
                      "kind": "權"}], v=1)
    with pytest.raises(RuntimeError, match="舊格式"):
        ca.build_events()


def test_cache_is_reused_only_once_the_period_has_settled(raw):
    p = raw / "twse_2026-09.json.gz"
    until = dt.date(2026, 9, 22)
    save_gz_json(p, {"until": "2026-09-22", "fetched": "2026-09-23", "v": ca.RAW_VERSION, "rows": []})
    assert not ca._settled(p, until)                 # 抓的時候交易所可能還會補
    save_gz_json(p, {"until": "2026-09-22", "fetched": "2026-10-22", "v": ca.RAW_VERSION, "rows": []})
    assert ca._settled(p, until)
    assert not ca._settled(p, dt.date(2026, 9, 30))  # 要的比快取涵蓋的還晚
    save_gz_json(p, {"until": "2026-09-22", "fetched": "2026-10-22", "v": 1, "rows": []})
    assert not ca._settled(p, until)                 # 舊格式
