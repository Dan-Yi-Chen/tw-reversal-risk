"""逐日快照的日曆:週六補行交易日要抓;加權指數有收盤的日子回空表算失敗(被擋),不算休市。

2026-11-17 抓 2016 起的資料時兩個都踩到:8 個週六補行交易日從來沒抓,證交所 2017-12-28 ~ 2018-06-01
連續 100 個交易日回空表被當成休市(而且報「失敗 0」)。
"""
from __future__ import annotations

import datetime as dt

import pytest

from twdata import config as C
from twdata import prices


@pytest.fixture
def quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_TWSE", tmp_path / "twse")
    monkeypatch.setattr(C, "RAW_TPEX", tmp_path / "tpex")
    monkeypatch.setattr(C, "ensure_dirs", lambda: None)
    monkeypatch.setattr(prices, "polite_sleep", lambda: None)
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)


def test_saturday_sessions_are_fetched_but_other_weekends_are_not(quiet, monkeypatch):
    calls = []
    monkeypatch.setattr(prices, "known_trading_days", lambda: set())
    monkeypatch.setattr(prices, "fetch_day", lambda m, d, **k: calls.append(d) or 100)
    prices.fetch_range(dt.date(2017, 9, 29), dt.date(2017, 10, 2), markets=("TWSE",), log=lambda *a: None)
    assert calls == [dt.date(2017, 9, 29), dt.date(2017, 9, 30), dt.date(2017, 10, 2)]   # 9/30 週六補行交易


def test_empty_reply_on_a_known_trading_day_is_a_failure(quiet, monkeypatch):
    monkeypatch.setattr(prices, "known_trading_days", lambda: {dt.date(2018, 1, 2)})
    monkeypatch.setattr(prices, "fetch_day", lambda m, d, **k: 0)
    st = prices.fetch_range(dt.date(2018, 1, 1), dt.date(2018, 1, 2), markets=("TWSE",), log=lambda *a: None)
    assert st["holiday"] == 1                                       # 1/1 元旦:日曆上沒有 → 休市
    assert [f["date"] for f in st["failed"]] == ["2018-01-02"]      # 1/2 有收盤卻回空 → 失敗


def test_saturday_sessions_match_the_index_calendar():
    """清單裡每一天都是週六;2019 起沒有週六開市。"""
    assert all(d.weekday() == 5 for d in prices.SATURDAY_SESSIONS)
    assert max(prices.SATURDAY_SESSIONS) < dt.date(2019, 1, 1)
