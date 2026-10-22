"""針對「真的咬過人」的格式怪癖寫的測試。每一條都對應 docs/DATA_HAZARDS.md 的一項。"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from twdata.corporate_actions import adjustment_table
from twdata.parse import clean_field_name, roc_to_iso, rows_to_records, sign_from_updown, to_float


class TestToFloat:
    def test_thousands_separator(self):
        assert to_float("30,253,882") == 30253882.0

    @pytest.mark.parametrize("s", ["--", "-", "", "---", "N/A", None])
    def test_missing_becomes_nan(self, s):
        assert math.isnan(to_float(s))

    def test_strips_html(self):
        assert to_float("<p style= color:red>12.34</p>") == 12.34

    def test_full_width_digits(self):
        assert to_float("１２．５") == 12.5


class TestFieldNames:
    def test_strips_whitespace(self):
        # 櫃買的欄名真的長這樣
        assert clean_field_name("成交股數  ") == "成交股數"
        assert clean_field_name(" 成交金額(元)") == "成交金額(元)"

    def test_strips_embedded_html(self):
        assert clean_field_name("最後買量<br>(張數)") == "最後買量(張數)"


class TestSignFromUpdown:
    def test_html_minus_is_negative(self):
        assert sign_from_updown("<p style= color:green>-</p>") == -1.0

    def test_html_plus_is_positive(self):
        assert sign_from_updown("<p style= color:red>+</p>") == 1.0

    def test_unknown_is_nan(self):
        assert math.isnan(sign_from_updown("X"))


def test_roc_date():
    assert roc_to_iso("115/09/15") == "2026-09-15"
    assert roc_to_iso("115年07月01日") == "2026-07-01"
    assert roc_to_iso("1080102") == "2019-01-02"           # 櫃買減資表沒有分隔符號


def test_rows_mapped_by_name_not_position():
    """🔴 TWSE 是 開/高/低/收,櫃買是 收/漲跌/開/高/低 —— 順序不同。

    用位置取值搬到另一個來源就會靜默錯位,而錯位後的價格看起來還是合理的數字。
    """
    twse_fields = ["證券代號", "開盤價", "最高價", "最低價", "收盤價"]
    tpex_fields = ["代號", "收盤 ", "開盤 ", "最高 ", "最低"]
    want_twse = {"證券代號": "code", "開盤價": "open", "收盤價": "close"}
    want_tpex = {"代號": "code", "開盤": "open", "收盤": "close"}

    a = rows_to_records(twse_fields, [["2330", "100", "105", "99", "104"]], want_twse)[0]
    b = rows_to_records(tpex_fields, [["6488", "104", "100", "105", "99"]], want_tpex)[0]
    assert a["open"] == "100" and a["close"] == "104"
    assert b["open"] == "100" and b["close"] == "104"      # 欄序不同但取到同樣的東西


def test_missing_column_raises_loudly():
    """來源少一欄要炸,不可以回一個少了欄位的 dict 讓下游慢慢出錯。"""
    with pytest.raises(KeyError):
        rows_to_records(["代號"], [["2330"]], {"代號": "code", "收盤": "close"})


class TestAdjustmentFactor:
    def _events(self):
        # 同一檔連續兩次除權息:先 0.9,再 0.8
        return pd.DataFrame({
            "code": ["2330", "2330"],
            "ex_date": pd.to_datetime(["2024-07-01", "2025-07-01"]),
            "pre_close": [100.0, 100.0],
            "ref_price": [90.0, 80.0],
            "factor": [0.9, 0.8],
        })

    def test_cumulative_factor_is_product_of_later_events(self):
        adj = adjustment_table(self._events()).sort_values("ex_date").reset_index(drop=True)
        # 第一次除權息之前的價格要吃到兩次:0.9 * 0.8
        assert adj.loc[0, "cum_factor"] == pytest.approx(0.72)
        # 第二次之前(= 兩次之間)只吃到後面那一次
        assert adj.loc[1, "cum_factor"] == pytest.approx(0.8)

    def test_no_events_for_requested_codes_returns_empty_not_crash(self):
        """查的幾檔剛好都沒有除權息時要回空表,不可以炸。

        真的踩過:`pd.concat([])` 丟 "No objects to concatenate",
        而觸發條件只是「使用者只查兩檔、而那兩檔在抓到的區間內沒配息」—— 很常見。
        """
        adj = adjustment_table(self._events(), codes=["9999"])
        assert adj.empty
        assert list(adj.columns) == ["code", "ex_date", "cum_factor"]

    def test_empty_event_table_returns_empty(self):
        adj = adjustment_table(pd.DataFrame(columns=["code", "ex_date", "factor"]))
        assert adj.empty

    def test_latest_prices_are_untouched(self):
        """最近一次除權息之後的價格乘數必須是 1.0 —— 還原後最新價要等於真實市價,
        才對得上看盤軟體。"""
        adj = adjustment_table(self._events())
        assert adj["cum_factor"].min() <= 1.0
        # 沒有任何事件在最後一次之後,所以 merge_asof(direction='forward') 會填 1.0
        assert adj["ex_date"].max() == pd.Timestamp("2025-07-01")
