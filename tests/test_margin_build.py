"""融資融券整理(`finmind_source.build_margin`):停止融資的那天,限額一律記 0。

來源在 2017-08-11 換了表示法:之前停止融資(註記有 "O")的股票照樣給限額,之後才記 0。
不統一的話,2017-08 以前不能融資的股票會被當成可以融資。
"""
from __future__ import annotations

import numpy as np

from twdata import finmind_source as fs
from twdata.net import save_gz_json


def _row(date, note, limit, buy=0):
    return {"date": date, "stock_id": "1201", "MarginPurchaseBuy": buy, "MarginPurchaseCashRepayment": 0,
            "MarginPurchaseLimit": limit, "MarginPurchaseSell": 0, "MarginPurchaseTodayBalance": 9000,
            "MarginPurchaseYesterdayBalance": 9000, "Note": note, "OffsetLoanAndShort": 0,
            "ShortSaleBuy": 0, "ShortSaleCashRepayment": 0, "ShortSaleLimit": limit, "ShortSaleSell": 0,
            "ShortSaleTodayBalance": 0, "ShortSaleYesterdayBalance": 0}


def test_suspended_margin_has_zero_limit_before_and_after_the_source_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "RAW_FM_MARGIN", tmp_path)
    rows = [_row("2016-01-04", " ", 126515, buy=150),        # 可以融資
            _row("2017-08-10", "OX ", 126515),               # 停止融資,但舊表示法照樣給限額
            _row("2017-08-11", "OX ", 0),                    # 新表示法:限額 0
            _row("2018-01-02", "X ", 126515, buy=3)]          # 只有停止融券,融資照常
    save_gz_json(tmp_path / "1201.json.gz", {"code": "1201", "kind": "margin", "rows": rows})
    mg = fs.build_margin().set_index("date")["margin_limit"]
    assert mg["2016-01-04"] == 126515
    assert mg["2017-08-10"] == 0 and mg["2017-08-11"] == 0
    assert mg["2018-01-02"] == 126515
    util = fs.build_margin().set_index("date")["margin_util"]
    assert np.isnan(util["2017-08-10"]) and np.isnan(util["2017-08-11"])
    assert util["2016-01-04"] > 0
