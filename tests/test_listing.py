"""上市櫃狀態判定的測試。

判準是「交易所當天的收盤行情裡有沒有這一檔」,不是名冊的上市日。
這裡用人造的小資料把三種情況都釘死:
  · 上櫃轉上市 —— 轉板前的歷史要留著,市場別逐日正確
  · 興櫃時期(FinMind 有、交易所行情裡沒有)—— 要被 load_prices 濾掉
  · 缺交易所快照的日子 —— 判斷不了,寧可保留也不要誤砍
"""
from __future__ import annotations

import pandas as pd
import pytest

from twdata import config as C
from twdata import share
from twdata.build import _listing_status
from twdata.load import load_prices

D1, D2, D3, D4 = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])


def _snapshots() -> pd.DataFrame:
    """交易所逐日快照。D4 只有上市的快照(上櫃那天抓失敗)。"""
    rows = [
        # 1111:D1 還在興櫃(兩個市場的行情都沒有它),D2 起在上櫃
        (D2, "1111", "TPEX", 5000), (D3, "1111", "TPEX", 6000),
        # 3333:D1 在上櫃,D2 轉上市
        (D1, "3333", "TPEX", 7000), (D2, "3333", "TWSE", 8000), (D3, "3333", "TWSE", 9000),
        (D4, "3333", "TWSE", 9500),
        # 4444:D2 掛牌但沒成交(佔位列)—— 仍然算上市櫃
        (D1, "4444", "TWSE", 100), (D2, "4444", "TWSE", None), (D3, "4444", "TWSE", 300),
        # 讓 D1~D3 兩個市場都有快照
        (D1, "9999", "TPEX", 1), (D3, "9999", "TPEX", 1), (D4, "2222", "TWSE", 1),
    ]
    return pd.DataFrame(rows, columns=["date", "code", "market", "volume_shares"])


def _finmind() -> pd.DataFrame:
    rows = [(D1, "1111"), (D2, "1111"), (D4, "1111"),
            (D1, "3333"), (D2, "3333"), (D3, "3333"),
            (D2, "4444")]
    return pd.DataFrame(rows, columns=["date", "code"]).assign(market=pd.NA)


def test_listed_status_three_states():
    fm = _finmind()
    listed, market = _listing_status(fm, _snapshots())
    got = dict(zip(zip(fm["date"], fm["code"]), listed.astype("object")))
    assert got[(D1, "1111")] == False            # noqa: E712 興櫃時期:兩個市場都有快照,但裡面沒有它
    assert got[(D2, "1111")] == True             # noqa: E712
    assert pd.isna(got[(D4, "1111")])            # D4 缺上櫃快照 → 判斷不了
    assert got[(D2, "4444")] == True             # noqa: E712 沒成交的佔位列也代表有掛牌
    assert str(listed.dtype) == "boolean"


def test_transfer_keeps_history_and_daily_market():
    """上櫃轉上市:轉板前的列要留著,而且那時候的市場別是 TPEX 不是 TWSE。"""
    fm = _finmind()
    listed, market = _listing_status(fm, _snapshots())
    m = fm.assign(listed=listed, market=market).set_index(["date", "code"])
    assert bool(m.loc[(D1, "3333"), "listed"]) is True
    assert m.loc[(D1, "3333"), "market"] == "TPEX"
    assert m.loc[(D2, "3333"), "market"] == "TWSE"
    # 興櫃時期的列沿用它第一次出現在行情裡的市場
    assert m.loc[(D1, "1111"), "market"] == "TPEX"


def _write_tidy(d, listed):
    d.mkdir(parents=True, exist_ok=True)
    px = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]),
        "code": ["1111", "1111", "1111"],
        "market": ["TPEX"] * 3,
        "open": [10.0, 10.5, 10.6], "high": [10.2, 10.8, 10.9],
        "low": [9.9, 10.4, 10.5], "close": [10.1, 10.7, 10.8],
        "volume_shares": pd.array([1000, 2000, 3000], dtype="Int64"),
        "turnover_twd": pd.array([10100, 21400, 32400], dtype="Int64"),
        "source": ["finmind"] * 3,
    })
    if listed is not None:
        px["listed"] = pd.array(listed, dtype="boolean")
    px.to_parquet(d / "prices_2020.parquet", index=False)
    pd.DataFrame({"code": ["1111"], "is_common_stock": [True]}).to_parquet(d / "universe.parquet", index=False)


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "tidy"
    monkeypatch.setattr(C, "TIDY", d)
    return d


def test_load_prices_drops_only_known_non_listed(home):
    _write_tidy(home, [False, True, None])
    px = load_prices(adjust=False)
    assert list(px["date"]) == list(pd.to_datetime(["2020-01-03", "2020-01-06"]))   # False 丟、<NA> 留
    assert len(load_prices(adjust=False, listed_only=False)) == 3


def test_old_data_without_listed_column_fails_loudly(home):
    """舊版資料沒有 listed 欄:要大聲失敗,不能安靜地退回名冊上市日那套錯的做法。"""
    _write_tidy(home, None)
    with pytest.raises(KeyError, match="listed"):
        load_prices(adjust=False)
    assert len(load_prices(adjust=False, listed_only=False)) == 3


def test_fingerprint_sees_listed_flag(home):
    """同樣的價格、不同的 listed 旗標 → load_prices 讀出來的列不同 → 指紋必須不同。"""
    _write_tidy(home, [False, True, True])
    a = share.fingerprint()
    _write_tidy(home, [True, True, True])
    assert share.fingerprint() != a


def test_fingerprint_unchanged_for_data_without_flags(home):
    """沒有可空布林欄的舊資料,指紋算法不能變 —— 否則已經發出去的資料包會被誤判成損壞。"""
    _write_tidy(home, None)
    sig = share.signatures()
    assert all("flags" not in s for s in sig.values())


# ---------------------------------------------------------------- 交易所逐列確認
def test_exchange_confirms_each_row():
    """冷門股連幾天同價同量是真的 —— 只有交易所自己的行情分得出它和「拿前一天的值填空」。"""
    from twdata.build import _exchange_confirmed
    ours = pd.DataFrame({"date": [D1, D2, D3, D4, D1], "code": ["2924"] * 4 + ["5555"],
                         "close": [35.3, 35.3, 35.3, 35.3, None]})
    exch = pd.DataFrame({"date": [D1, D2, D3, D1], "code": ["2924", "2924", "2924", "5555"],
                         "close": [35.3, 35.3, None, 20.0], "volume_shares": [2000, 2000, 0, 1000]})
    got = _exchange_confirmed(ours, exch).tolist()
    # D1/D2 交易所有同價成交;D3 交易所說那天沒成交(來源在填值);D4 交易所沒行情;5555 這列沒有價格
    assert got[:2] == [True, True] and got[2] is False and got[3] is pd.NA and got[4] is pd.NA
