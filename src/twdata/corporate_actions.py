"""除權息 → 還原股價因子。

## 為什麼非做不可

除權息當天股價會往下跳,但那**不是下跌** —— 那是把股利發出去了。
用未還原的收盤價算報酬,會把配息當成虧損。實際量過的影響:
除權息旺季(7–9 月)的單檔勝率比其他月份低 4.1pp(t=−4.21),
而長期回看視窗的累計價格尺度漂移中位數可以到 **29.5%**(P90 70%)。
任何「今天的價格 vs 兩年前的價格」型特徵,不還原就是在比兩條不同的尺。

## 來源

    上市 https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate=&endDate=
    上櫃 https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate=&endDate=

⚠️ 上櫃那個端點的參數名一定要是 `startDate`/`endDate`。傳 `date=` 會被**無聲忽略**,
   回給你的是今天的「即將除權息」公告板 —— 看起來是正常 JSON,其實完全不是歷史表。
⚠️ 兩邊都逐月抓(一次要太長的區間會被截斷或逾時)。

## 還原方式

每個事件的因子 = 除權息參考價 / 除權息前收盤價(例:23.25 / 24.05 = 0.9667)。
**向後還原**(backward adjust):把除權息日**之前**的所有價格乘上該日之後所有因子的累乘積。
這樣最新一天的價格 = 真實市價(方便跟看盤軟體對照),歷史被縮放到同一條尺上。

## 🔴 這裡蓋不到的:減資與面額變更

`減資`(capital reduction)換發新股不在上面兩張表裡 —— 它走的是「停止買賣 → 恢復買賣
並給新的參考價」。本專案**沒有**自動處理它。
取而代之的做法是 `twdata doctor` 會**偵測無法用除權息解釋的隔夜跳空**並列出來,
讓你知道哪些檔、哪些日子的還原是不完整的。
**寧可標示出「這裡我不確定」,也不要假裝已經處理好。**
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
              "除權息參考價": "ref_price", "權/息": "kind"}
_TPEX_COLS = {"除權息日期": "ex_date", "代號": "code", "除權息前收盤價": "pre_close",
              "除權息參考價": "ref_price", "權/息": "kind"}


def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        first = dt.date(y, m, 1)
        last = (dt.date(y + (m == 12), (m % 12) + 1, 1) - dt.timedelta(days=1))
        yield first, min(last, end)
        y, m = y + (m == 12), (m % 12) + 1


def fetch_range(start: dt.date, end: dt.date, *, force: bool = False, log=print) -> int:
    C.ensure_dirs()
    n_saved = 0
    for a, b in _months(start, end):
        for mkt in ("TWSE", "TPEX"):
            p = C.RAW_CORP / f"{mkt.lower()}_{a:%Y-%m}.json.gz"
            if p.exists() and not force:
                continue
            if mkt == "TWSE":
                j = get_json(TWSE_URL.format(s=f"{a:%Y%m%d}", e=f"{b:%Y%m%d}"), expect_keys=("stat",))
                fields, data = j.get("fields", []), j.get("data") or []
                cols = _TWSE_COLS
            else:
                j = get_json(TPEX_URL.format(s=f"{a:%Y/%m/%d}", e=f"{b:%Y/%m/%d}"), expect_keys=("stat",))
                tb = (j.get("tables") or [{}])[0]
                fields, data = tb.get("fields", []), tb.get("data") or []
                cols = _TPEX_COLS
            recs = rows_to_records(fields, data, cols) if data else []
            save_gz_json(p, {"market": mkt, "month": f"{a:%Y-%m}", "n_rows": len(recs), "rows": recs})
            n_saved += len(recs)
            polite_sleep()
        log(f"  除權息 {a:%Y-%m} 完成")
    return n_saved


def build_events() -> pd.DataFrame:
    """所有除權息事件 → DataFrame(code, ex_date, pre_close, ref_price, factor, kind, market)。"""
    rows = []
    for p in sorted(C.RAW_CORP.glob("*.json.gz")):
        blob = load_gz_json(p)
        for r in blob["rows"]:
            rows.append({**r, "market": blob["market"]})
    if not rows:
        return pd.DataFrame(columns=["code", "ex_date", "pre_close", "ref_price", "factor", "kind", "market"])
    df = pd.DataFrame(rows)
    df["code"] = df["code"].astype(str).str.strip()          # 🔴 名稱/代號欄尾巴有空白
    df["ex_date"] = pd.to_datetime(df["ex_date"].map(roc_to_iso))
    for c in ("pre_close", "ref_price"):
        df[c] = df[c].map(to_float)
    df["factor"] = df["ref_price"] / df["pre_close"]
    # 因子必須落在合理範圍。>1.05 或 <0.3 幾乎一定是解析錯或來源錯,不要默默拿去還原。
    bad = ~df["factor"].between(0.3, 1.05)
    if bad.any():
        df.loc[bad, "factor"] = float("nan")
    df["kind"] = df["kind"].astype(str).str.strip()
    return (df.dropna(subset=["factor"])
              .drop_duplicates(subset=["code", "ex_date"], keep="last")
              .sort_values(["code", "ex_date"]).reset_index(drop=True))


def adjustment_table(events: pd.DataFrame, codes=None) -> pd.DataFrame:
    """每檔每個除權息日的**向後還原乘數**。

    回傳 (code, ex_date, cum_factor):把 `ex_date` **之前**(不含當天)的價格乘上 cum_factor
    就得到還原價。最後一段(最近一次除權息之後)的乘數是 1.0,所以最新價格不會被動到。
    """
    empty = pd.DataFrame({"code": pd.Series(dtype="object"),
                          "ex_date": pd.Series(dtype="datetime64[ns]"),
                          "cum_factor": pd.Series(dtype="float64")})
    if events.empty:
        return empty
    ev = events if codes is None else events[events["code"].isin(set(codes))]
    if ev.empty:
        # 這幾檔在已抓到的區間內沒有除權息 —— 正常情況(不是錯誤)。
        # 回空表讓 merge_asof 把還原乘數填 1.0,不要讓 pd.concat([]) 炸掉。
        return empty
    out = []
    for code, g in ev.sort_values("ex_date").groupby("code", sort=False):
        f = g["factor"].to_numpy()
        # 由後往前累乘:第 i 個事件日之前的價格要乘上 f[i] * f[i+1] * ... * f[-1]
        cum = f[::-1].cumprod()[::-1]
        out.append(pd.DataFrame({"code": code, "ex_date": g["ex_date"].to_numpy(), "cum_factor": cum}))
    return pd.concat(out, ignore_index=True)
