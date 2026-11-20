"""除權息、減資、面額變更 → 還原股價因子。

## 為什麼非做不可

除權息當天股價會往下跳,但那**不是下跌** —— 那是把股利發出去了。
用未還原的收盤價算報酬,會把配息當成虧損。本專案實測:
5278 五年配息 21 次,累積報酬未還原 −86.2%、還原後 −65.4%,差 20.8 個百分點。
任何「今天的價格 vs 兩年前的價格」型特徵,不還原就是在比兩條不同的尺。

## 來源

    除權息    上市 https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate=&endDate=
              上櫃 https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate=&endDate=
    減資      上市 https://www.twse.com.tw/rwd/zh/reducation/TWTAUU?startDate=&endDate=
              上櫃 https://www.tpex.org.tw/www/zh-tw/bulletin/revivt?startDate=&endDate=
    面額變更  上市 https://www.twse.com.tw/rwd/zh/change/TWTB8U?startDate=&endDate=
              上櫃 https://www.tpex.org.tw/www/zh-tw/bulletin/pvChgRslt?startDate=&endDate=

⚠️ 上櫃的端點參數名一定要是 `startDate`/`endDate`。傳 `date=` 會被**無聲忽略**,
   回給你的是今天的「即將除權息」公告板 —— 看起來是正常 JSON,其實完全不是歷史表。
⚠️ 除權息逐月抓、減資與面額變更逐年抓(一次要太長的區間會被截斷、逾時或回 0 筆)。
⚠️ 還沒結束的月份 / 年份,抓到的只是「到抓的那天為止」。所以快取檔要等期間結束 7 天之後
   才算定案,在那之前每次都重抓 —— 早期版本「檔案存在就跳過」,當月永遠停在第一次抓的那天。

## 還原方式

每個事件的因子 = 還原用參考價 / 事件前收盤價(例:23.25 / 24.05 = 0.9667)。
**向後還原**(backward adjust):把事件日**之前**的所有價格乘上該日之後所有因子的累乘積。
這樣最新一天的價格 = 真實市價(方便跟看盤軟體對照),歷史被縮放到同一條尺上。

還原用參考價:

- **除權息用「減除股利參考價」,不是表上的「除權息參考價」。**
  🔴 現金增資的除權是理論值 —— 交易所當天的開盤競價基準仍是前收,漲跌停也從前收算。
  實例:1475 業旺 2021-04-15 除權息參考價 44.06,開盤競價基準 47.15(= 前收),當天漲停 51.80;
  照理論值還原會造出 +17.6% 的假跳動。減除股利參考價只扣現金股利與配股,現金增資那部分不動。
  也就是說,還原價追的是「不認購的股東」看到的價格 —— 認購要另外拿錢出來,不是白拿的股利。
  交易所的規則是漲停從前收算、跌停從理論除權價算,所以除權當天價格可以落在兩者之間:
  2019-2026 共 754 次,理論稀釋平均 −2.5%,除權當天平均跌 −1.7%(市場反映了一部分),
  這一段會留在還原價裡,是真實的價格變動。
- **減資、面額變更用「恢復買賣參考價」**(= 恢復買賣那天的開盤基準)。這兩種公司行為不在
  除權息表裡,走的是「停止買賣 → 恢復買賣並給新參考價」,停止買賣通常 8~20 天。
  2019-01 ~ 2026-09 共 340 件(減資 316、面額變更 24)。沒還原的話,減資那天一跳中位數 +52%、
  面額變更 −83%,會造出假的急漲事件與假的停損 / 停利。
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import config as C
from .net import get_json, load_gz_json, polite_sleep, save_gz_json
from .parse import rows_to_records, roc_to_iso, to_float

TWSE_URL = ("https://www.twse.com.tw/rwd/zh/exRight/TWT49U"
            "?startDate={s}&endDate={e}&response=json")
TPEX_URL = ("https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ"
            "?startDate={s}&endDate={e}&response=json")

_TWSE_COLS = {"資料日期": "ex_date", "股票代號": "code", "除權息前收盤價": "pre_close",
              "除權息參考價": "ref_theoretical", "減除股利參考價": "ref_price", "開盤競價基準": "open_base",
              "權/息": "kind"}
_TPEX_COLS = {"除權息日期": "ex_date", "代號": "code", "除權息前收盤價": "pre_close",
              "除權息參考價": "ref_theoretical", "減除股利參考價": "ref_price", "開始交易基準價": "open_base",
              "權/息": "kind"}

# 減資 / 面額變更:(市場, 種類) → (網址, 欄名對應)。逐年抓,{s}/{e} 是那一年的起訖日
_CAPITAL = {
    ("TWSE", "減資"): ("https://www.twse.com.tw/rwd/zh/reducation/TWTAUU?startDate={s:%Y%m%d}&endDate={e:%Y%m%d}&response=json",
                     {"恢復買賣日期": "ex_date", "股票代號": "code", "停止買賣前收盤價格": "pre_close",
                      "恢復買賣參考價": "ref_price"}),
    ("TWSE", "面額變更"): ("https://www.twse.com.tw/rwd/zh/change/TWTB8U?startDate={s:%Y%m%d}&endDate={e:%Y%m%d}&response=json",
                       {"恢復買賣日期": "ex_date", "股票代號": "code", "停止買賣前收盤價格": "pre_close",
                        "恢復買賣參考價": "ref_price"}),
    ("TPEX", "減資"): ("https://www.tpex.org.tw/www/zh-tw/bulletin/revivt?startDate={s:%Y/%m/%d}&endDate={e:%Y/%m/%d}&response=json",
                     {"恢復買賣日期": "ex_date", "股票代號": "code", "最後交易日之收盤價格": "pre_close",
                      "減資恢復買賣開始日參考價格": "ref_price"}),
    ("TPEX", "面額變更"): ("https://www.tpex.org.tw/www/zh-tw/bulletin/pvChgRslt?startDate={s:%Y/%m/%d}&endDate={e:%Y/%m/%d}&response=json",
                       {"恢復買賣日期": "ex_date", "證券代號": "code", "最後交易日之收盤價格": "pre_close",
                        "恢復買賣開始參考價": "ref_price"}),
}
_CAPITAL_SLUG = {"減資": "reduction", "面額變更": "parvalue"}

RAW_VERSION = 2          # v2:除權息多存「減除股利參考價」與開盤基準。v1 的檔案會被重抓
SETTLE_DAYS = 7          # 期間結束幾天後抓到的才算定案

_COLUMNS = ["code", "ex_date", "pre_close", "ref_price", "ref_theoretical", "factor", "kind", "market"]

# 官方三張公司行為表(除權息、減資、面額變更)都沒有,但交易所自己的價格表查得到的事件。
# 每一筆都要附證據(哪一張表、哪一天、哪個數字);官方表之後補上同一天的同一檔時,用官方的。
MANUAL_EVENTS: tuple[dict, ...] = (
    dict(code="8101", ex_date="2024-11-19", pre_close=1.90, ref_price=9.50, kind="減資(手動)", market="TWSE",
         evidence="證交所 STOCK_DAY 8101:2024-08-21 收盤 1.90(停止買賣前最後一個交易日);"
                  "證交所股價升降幅度 TWT84U 2024-11-19:開盤競價基準 9.50、漲停 10.45(恢復買賣);"
                  "9.50 ÷ 1.90 = 5.0(每 1,000 股換 200 股)。2026-11-17 查核。"),
)


def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        first = dt.date(y, m, 1)
        last = (dt.date(y + (m == 12), (m % 12) + 1, 1) - dt.timedelta(days=1))
        yield first, min(last, end)          # 一律從月初抓:快取檔是整個月的,不能只有後半月
        y, m = y + (m == 12), (m % 12) + 1


def _settled(p, until: dt.date) -> bool:
    """快取檔可以直接用:新格式、涵蓋到 `until`,而且是 `until` 過了 SETTLE_DAYS 天以後才抓的。"""
    if not p.exists():
        return False
    b = load_gz_json(p)
    return (b.get("v", 1) >= RAW_VERSION and b.get("until", "") >= until.isoformat()
            and b.get("fetched", "") >= (until + dt.timedelta(days=SETTLE_DAYS)).isoformat())


def _table(j: dict) -> tuple[list, list]:
    """證交所回 fields/data;櫃買包在 tables[0] 裡。沒有事件時兩邊都可能沒有這些鍵。"""
    if "tables" in j:
        tb = (j.get("tables") or [{}])[0]
        return tb.get("fields") or [], tb.get("data") or []
    return j.get("fields") or [], j.get("data") or []


def fetch_range(start: dt.date, end: dt.date, *, force: bool = False, log=print) -> int:
    """抓 [start, end] 的除權息(逐月)與減資、面額變更(逐年)。回傳這次新存的事件數。"""
    C.ensure_dirs()
    today = dt.date.today().isoformat()
    n_saved = 0
    for a, b in _months(start, end):
        for mkt in ("TWSE", "TPEX"):
            p = C.RAW_CORP / f"{mkt.lower()}_{a:%Y-%m}.json.gz"
            if not force and _settled(p, b):
                continue
            if mkt == "TWSE":
                j = get_json(TWSE_URL.format(s=f"{a:%Y%m%d}", e=f"{b:%Y%m%d}"), expect_keys=("stat",))
                cols = _TWSE_COLS
            else:
                j = get_json(TPEX_URL.format(s=f"{a:%Y/%m/%d}", e=f"{b:%Y/%m/%d}"), expect_keys=("stat",))
                cols = _TPEX_COLS
            fields, data = _table(j)
            recs = rows_to_records(fields, data, cols) if data else []
            save_gz_json(p, {"market": mkt, "month": f"{a:%Y-%m}", "until": b.isoformat(), "fetched": today,
                             "v": RAW_VERSION, "n_rows": len(recs), "rows": recs})
            n_saved += len(recs)
            polite_sleep()
        log(f"  除權息 {a:%Y-%m} 完成")

    for y in range(start.year, end.year + 1):
        a, b = dt.date(y, 1, 1), min(dt.date(y, 12, 31), end)
        for (mkt, kind), (url, cols) in _CAPITAL.items():
            p = C.RAW_CORP / f"capital_{mkt.lower()}_{_CAPITAL_SLUG[kind]}_{y}.json.gz"
            if not force and _settled(p, b):
                continue
            fields, data = _table(get_json(url.format(s=a, e=b), expect_keys=("stat",)))
            recs = rows_to_records(fields, data, cols) if data else []
            save_gz_json(p, {"market": mkt, "kind": kind, "year": y, "until": b.isoformat(), "fetched": today,
                             "v": RAW_VERSION, "n_rows": len(recs), "rows": recs})
            n_saved += len(recs)
            polite_sleep()
        log(f"  減資 / 面額變更 {y} 完成")
    return n_saved


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["code"] = df["code"].astype(str).str.strip()          # 🔴 名稱/代號欄尾巴有空白
    df["ex_date"] = pd.to_datetime(df["ex_date"].map(roc_to_iso))
    for c in ("pre_close", "ref_price", "ref_theoretical", "open_base"):
        if c in df:
            df[c] = df[c].map(to_float)
    df["factor"] = df["ref_price"] / df["pre_close"]
    df["kind"] = df["kind"].astype(str).str.strip()
    return df


def _dividend_events() -> pd.DataFrame:
    rows = []
    for p in sorted([*C.RAW_CORP.glob("twse_*.json.gz"), *C.RAW_CORP.glob("tpex_*.json.gz")]):
        blob = load_gz_json(p)
        if blob.get("v", 1) < RAW_VERSION:
            raise RuntimeError(f"{p.name} 是舊格式(沒有『減除股利參考價』,現金增資會被當成除權)—— "
                               f"先跑 `twdata corp-actions --from 2019-01-01` 重抓再 build")
        rows += [{**r, "market": blob["market"]} for r in blob["rows"]]
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    df = _frame(rows)
    # 還原用參考價要對得上交易所當天實際的開盤基準(基準會進位到跳動單位,容許 1%),
    # 對不上的幾乎一定是解析錯或來源錯,不要默默拿去還原。
    # 早期版本用固定範圍 0.3~1.05 擋,結果把 5314 世紀 2026-08-14 的大比例配股
    # (因子 0.24,交易所開始交易基準價 14.75)也擋掉了,那天就變成一個 −74% 的假跳空。
    ok = (df["factor"] > 0) & (df["factor"] <= 1.05) & ((df["ref_price"] / df["open_base"] - 1).abs() <= 0.01)
    return df[ok].drop_duplicates(subset=["code", "ex_date"], keep="last")[_COLUMNS]


def _capital_events() -> pd.DataFrame:
    rows = []
    for p in sorted(C.RAW_CORP.glob("capital_*.json.gz")):
        blob = load_gz_json(p)
        rows += [{**r, "kind": blob["kind"], "market": blob["market"]} for r in blob["rows"]]
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    for r in rows:
        r["ref_theoretical"] = r["ref_price"]
    df = _frame(rows)
    # 減資可以讓參考價變成 10 倍(3095 及成 2.77 → 30.27),面額 10 元改 1 元是 0.1 倍
    df = df[df["factor"].between(0.01, 100)]
    return df.drop_duplicates(subset=["code", "ex_date"], keep="last")[_COLUMNS]


def _manual_events() -> pd.DataFrame:
    if not MANUAL_EVENTS:
        return pd.DataFrame(columns=_COLUMNS)
    df = pd.DataFrame([{**r, "ref_theoretical": r["ref_price"]} for r in MANUAL_EVENTS])
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    df["factor"] = df["ref_price"] / df["pre_close"]
    return df[_COLUMNS]


def build_events() -> pd.DataFrame:
    """所有事件 → DataFrame(code, ex_date, pre_close, ref_price, ref_theoretical, factor, kind, market)。

    官方表沒有的事件用 `MANUAL_EVENTS` 補;同一檔同一天官方表也有的話,只用官方的。
    """
    parts = [f for f in (_dividend_events(), _capital_events()) if not f.empty]
    manual = _manual_events()
    if parts and not manual.empty:
        have = pd.MultiIndex.from_frame(pd.concat(parts)[["code", "ex_date"]])
        manual = manual[~pd.MultiIndex.from_frame(manual[["code", "ex_date"]]).isin(have)]
    if not manual.empty:
        parts.append(manual)
    if not parts:
        return pd.DataFrame(columns=_COLUMNS)
    ev = pd.concat(parts, ignore_index=True).sort_values(["code", "ex_date"])
    # 同一檔同一天兩種事件都有的話(2019-2026 實測沒有)因子相乘,種類並列
    if ev.duplicated(["code", "ex_date"]).any():
        ev = (ev.groupby(["code", "ex_date"], as_index=False, sort=False)
                .agg(pre_close=("pre_close", "first"), ref_price=("ref_price", "last"),
                     ref_theoretical=("ref_theoretical", "last"), factor=("factor", "prod"),
                     kind=("kind", "+".join), market=("market", "first")))
    return ev[_COLUMNS].reset_index(drop=True)


def adjustment_table(events: pd.DataFrame, codes=None) -> pd.DataFrame:
    """每檔每個事件日的**向後還原乘數**。

    回傳 (code, ex_date, cum_factor):把 `ex_date` **之前**(不含當天)的價格乘上 cum_factor
    就得到還原價。最後一段(最近一次事件之後)的乘數是 1.0,所以最新價格不會被動到。
    """
    empty = pd.DataFrame({"code": pd.Series(dtype="object"),
                          "ex_date": pd.Series(dtype="datetime64[ns]"),
                          "cum_factor": pd.Series(dtype="float64")})
    if events.empty:
        return empty
    ev = events if codes is None else events[events["code"].isin(set(codes))]
    if ev.empty:
        # 這幾檔在已抓到的區間內沒有事件 —— 正常情況(不是錯誤)。
        # 回空表讓 merge_asof 把還原乘數填 1.0,不要讓 pd.concat([]) 炸掉。
        return empty
    out = []
    for code, g in ev.sort_values("ex_date").groupby("code", sort=False):
        f = g["factor"].to_numpy()
        # 由後往前累乘:第 i 個事件日之前的價格要乘上 f[i] * f[i+1] * ... * f[-1]
        cum = f[::-1].cumprod()[::-1]
        out.append(pd.DataFrame({"code": code, "ex_date": g["ex_date"].to_numpy(), "cum_factor": cum}))
    return pd.concat(out, ignore_index=True)
