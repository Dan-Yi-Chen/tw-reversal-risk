"""逐交易日抓「全市場當日收盤行情」快照(上市 TWSE + 上櫃 TPEx)。

## 為什麼是「逐日快照」而不是「逐檔歷史」

這是整個專案最重要的一個架構決定。

抓法有兩種:
  (A) 拿今天的股票清單,對每一檔去抓它的歷史  ← **會有存活者偏誤**
  (B) 對每一個交易日,抓當天全市場的收盤行情  ← 本專案用這個

(A) 的問題是:今天的清單裡**沒有已經下市的公司**。那些公司多半是跌到下市的輸家,
把它們整批漏掉,任何動能/突破/反轉的回測都會系統性偏樂觀。
(B) 則是「當天有交易的都會出現在當天的檔案裡」,所以下市股票在它還活著的那些日子
自然被記錄下來 —— **原始層天生沒有存活者偏誤**。

代價是檔案多(一天一個檔)。這是對的代價。

## 端點

  上市  https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date=YYYYMMDD&type=ALL&response=json
        個股在 `tables` 裡標題含「每日收盤行情」的那一張(目前是 index 8,**但不要寫死索引**)。
  上櫃  https://www.tpex.org.tw/www/zh-tw/afterTrading/otc?date=YYYY/MM/DD&type=EW&response=json

⚠️ 非交易日會回 `stat != OK` 或空表 —— 那不是錯誤,是「這天沒開市」,要當正常情況處理。
🔴 但**被暫時擋掉時也會回空表**(2026-11-17 抓 2016 起的資料:證交所 2017-12-28 ~ 2018-06-01 連續 100 個交易日
   都回空,被當成休市,而且「失敗 0」)。所以只要手上有加權指數的交易日曆(`twdata market` 抓過),
   日曆上有收盤的日子回空表就算**失敗**,等一下再試;沒有日曆時照舊當休市,`twdata doctor` 的
   「上市櫃狀態」會列出缺快照的日子。
🔴 週六也可能開市:補行交易日(`SATURDAY_SESSIONS`)。舊版一律跳過週末,8 天的快照從來沒抓過。
"""
from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path

from . import config as C
from .net import FetchError, get_json, load_gz_json, polite_sleep, save_gz_json
from .parse import clean_field_name, rows_to_records

# 週六補行交易日。來源:加權指數歷史(證交所 MI_5MINS_HIST 與 FinMind TAIEX 兩邊一致,2026-11-17 查)。
# 只列 2016 以後;2019 起沒有週六開市。要抓 2016 以前的資料,先把那幾年的補行交易日加進來。
SATURDAY_SESSIONS = frozenset(dt.date.fromisoformat(d) for d in (
    "2016-01-30", "2016-06-04", "2016-09-10", "2017-02-18", "2017-06-03", "2017-09-30",
    "2018-03-31", "2018-12-22"))
BLOCKED_WAIT = 60        # 交易日卻回空表(多半是被擋):等幾秒再繼續

TWSE_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={d}&type=ALL&response=json"
TPEX_URL = "https://www.tpex.org.tw/www/zh-tw/afterTrading/otc?date={d}&type=EW&response=json"

_CODE_RE = re.compile(C.COMMON_STOCK_RE)

# 來源欄名 → 統一欄名。單位直接寫進欄名,不留給人猜。
_TWSE_COLS = {
    "證券代號": "code", "證券名稱": "name", "成交股數": "volume_shares",
    "成交筆數": "trades", "成交金額": "turnover_twd", "開盤價": "open",
    "最高價": "high", "最低價": "low", "收盤價": "close",
}
_TPEX_COLS = {
    "代號": "code", "名稱": "name", "成交股數": "volume_shares",
    "成交筆數": "trades", "成交金額(元)": "turnover_twd", "開盤": "open",
    "最高": "high", "最低": "low", "收盤": "close",
}


def raw_path(market: str, day: dt.date) -> Path:
    base = C.RAW_TWSE if market == "TWSE" else C.RAW_TPEX
    return base / f"{day.year}" / f"{day.isoformat()}.json.gz"


def _pick_stock_table(tables: list[dict]) -> dict:
    """從 MI_INDEX 的多張表裡挑出個股表 —— **用標題找,不要寫死索引**。

    ⚠️ 目前個股表是 tables[8],但前面七張是各種指數,交易所改版時數量會變。
    寫死 8 的話改版當天不會報錯,只會安靜地把「價格指數」當成個股資料解析。
    """
    for t in tables:
        if "每日收盤行情" in str(t.get("title", "")):
            return t
    titles = [str(t.get("title", ""))[:30] for t in tables]
    raise FetchError(f"MI_INDEX 找不到個股表,拿到的表是: {titles}")


def fetch_day(market: str, day: dt.date, *, keep_all: bool = False, force: bool = False) -> int:
    """抓一天。回傳寫入的列數;非交易日回 0。已經有檔案就跳過(可續跑)。"""
    p = raw_path(market, day)
    if p.exists() and not force:
        return -1                                        # -1 = 跳過
    if market == "TWSE":
        j = get_json(TWSE_URL.format(d=day.strftime("%Y%m%d")), expect_keys=("stat",))
        if str(j.get("stat")) != "OK" or not j.get("tables"):
            return 0                                     # 非交易日
        t = _pick_stock_table(j["tables"])
        fields, data, cols = t["fields"], t["data"], _TWSE_COLS
    else:
        j = get_json(TPEX_URL.format(d=day.strftime("%Y/%m/%d")), expect_keys=("stat",))
        if str(j.get("stat")).lower() != "ok" or not j.get("tables"):
            return 0
        t = j["tables"][0]
        if not t.get("data"):
            return 0
        fields, data, cols = t["fields"], t["data"], _TPEX_COLS

    recs = rows_to_records(fields, data, cols)
    if not keep_all:
        recs = [r for r in recs if _CODE_RE.match(str(r["code"]).strip())]
    save_gz_json(p, {
        "market": market, "date": day.isoformat(), "n_rows": len(recs),
        "source_fields": [clean_field_name(f) for f in fields], "rows": recs,
    })
    return len(recs)


def known_trading_days() -> set[dt.date]:
    """加權指數有收盤的日子(`twdata market` 抓過才有,沒有就回空集合)。只用來判斷「回空表是不是被擋」。"""
    try:
        from .market import _parse, _raw_path
        p = _raw_path("TAIEX")
        return set(_parse(load_gz_json(p))["date"].dt.date) if p.exists() else set()
    except Exception:                                    # 外部資料壞了不擋抓價格,只是少一道檢查
        return set()


def fetch_range(start: dt.date, end: dt.date, markets=("TWSE", "TPEX"),
                *, keep_all: bool = False, force: bool = False, log=print) -> dict:
    """抓一段日期。週末跳過(補行交易日除外),國定假日靠端點回空表判斷 ——
    但加權指數那天有收盤的話,回空表算失敗(被擋),不算休市。"""
    C.ensure_dirs()
    stats = {"fetched": 0, "skipped": 0, "holiday": 0, "rows": 0, "failed": []}
    cal = known_trading_days()
    day = start
    while day <= end:
        if day.weekday() >= 5 and day not in SATURDAY_SESSIONS and day not in cal:
            day += dt.timedelta(days=1)
            continue
        for mkt in markets:
            try:
                n = fetch_day(mkt, day, keep_all=keep_all, force=force)
            except FetchError as e:
                stats["failed"].append({"market": mkt, "date": day.isoformat(), "error": str(e)[:200]})
                log(f"  [{day}] {mkt} 失敗: {str(e)[:120]}")
                continue
            if n == -1:
                stats["skipped"] += 1
                continue
            polite_sleep()
            if n == 0 and day in cal:
                msg = "加權指數那天有收盤,端點卻回空表 —— 多半是被暫時擋掉,晚點重跑同一段(已抓到的會跳過)"
                stats["failed"].append({"market": mkt, "date": day.isoformat(), "error": msg})
                log(f"  [{day}] {mkt} 失敗: {msg}")
                time.sleep(BLOCKED_WAIT)
            elif n == 0:
                stats["holiday"] += 1
            else:
                stats["fetched"] += 1
                stats["rows"] += n
        if day.day == 1 or day == end:
            log(f"  …{day} · 已抓 {stats['fetched']} 個(市場×日) · 跳過 {stats['skipped']} · "
                f"非交易日 {stats['holiday']} · 失敗 {len(stats['failed'])}")
        day += dt.timedelta(days=1)
    return stats


def iter_raw(market: str):
    base = C.RAW_TWSE if market == "TWSE" else C.RAW_TPEX
    for p in sorted(base.rglob("*.json.gz")):
        yield load_gz_json(p)
