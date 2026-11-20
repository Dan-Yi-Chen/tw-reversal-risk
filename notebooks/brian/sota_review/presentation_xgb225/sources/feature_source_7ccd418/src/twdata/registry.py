"""🔌 **資料來源註冊表 —— 新增一個來源只要在這裡加一筆。**

`build` 與 CLI 都是走這張表,不是寫死的 if/else。所以新增「三大法人買賣超」這種來源時,
你不需要動 `build.py` 也不需要動 `cli.py`。

## 新增一個來源的完整步驟

1. `schema.py` 加一個 `Table(...)` 定義欄位與單位
2. 新增 `src/twdata/你的來源.py`,裡面兩個函式:

       def fetch_range(start, end, *, force=False, log=print) -> dict   # 抓 → 存進 data/raw/
       def build_xxx() -> pd.DataFrame                                   # raw → 符合規格的 DataFrame

3. 回到這裡加一個 `Source(...)`

完成。`twdata <你的來源名>`、`twdata all`、`twdata build`、`doctor` 都會自動認得。

## 每個來源模組必須遵守的約定

* **fetch 只寫 `data/raw/`,build 只讀 `data/raw/`。** build 不可以連網。
  這樣才能「砍掉 tidy 重跑」而不用重抓。
* **fetch 要可續跑**:已經抓過的跳過,中斷再跑不會重抓也不會漏。
* **抓不到要丟例外,不要回空表。** 「沒有資料」跟「抓失敗」必須分得出來 ——
  靜默退回是本專案第 9 條資料地雷。
* **原子寫入**:用 `net.write_atomic` / `net.save_gz_json`,不要直接 open().write()。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from . import corporate_actions, disposition, finmind_source, market, prices, schema, universe


@dataclass(frozen=True)
class Source:
    name: str                                   # CLI 子指令名
    desc: str
    table: schema.Table                         # 產生哪張 tidy 表
    build: Callable[[], pd.DataFrame]
    fetch: Callable | None = None               # None = 不需要抓(由別的來源的 raw 推導)
    order: int = 50                             # `all` 的執行順序,小的先跑
    needs_token: bool = False                   # 是否建議設 FINMIND_TOKEN


def _build_prices() -> pd.DataFrame:
    from .build import build_prices
    return build_prices()


SOURCES: tuple[Source, ...] = (
    # 🔴 順序有意義:證交所逐日快照要先跑,FinMind 的代號清單從它來(那份才含已下市公司)。
    #    顛倒過來 FinMind 會退用「今天還在市的股票」,存活者偏誤就整個回來了。
    Source("fetch", "逐日全市場行情(證交所/櫃買直連 —— 也是代號清單的來源)",
           schema.PRICES, _build_prices, prices.fetch_range, order=10),
    Source("fetch-finmind", "日行情(FinMind,主要價格來源)",
           schema.PRICES, _build_prices, finmind_source.fetch_prices, order=20, needs_token=True),
    Source("margin", "融資融券(FinMind)",
           schema.MARGIN, finmind_source.build_margin, finmind_source.fetch_margin,
           order=30, needs_token=True),
    Source("corp-actions", "除權息(還原權值要用)",
           schema.CORP_ACTIONS, corporate_actions.build_events, corporate_actions.fetch_range, order=40),
    Source("disposition", "處置股公告",
           schema.DISPOSITION, disposition.build_flags, disposition.fetch_range, order=50),
    Source("universe", "證券名冊 / 上市日 / 創新板",
           schema.UNIVERSE, lambda: universe.build_universe(common_only=False), None, order=5),
    Source("market", "外部市場(台股/韓股/美股指數、VIX、黃金、油價、匯率、美債)",
           schema.MARKET, market.build_market, market.fetch_range, order=60, needs_token=True),
)

BY_NAME: dict[str, Source] = {s.name: s for s in SOURCES}


def in_order() -> list[Source]:
    return sorted(SOURCES, key=lambda s: s.order)


def fetchable() -> list[Source]:
    return [s for s in in_order() if s.fetch is not None]
