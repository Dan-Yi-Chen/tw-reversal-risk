"""跨來源抽樣驗證:Naver 跟 Yahoo Finance 對不對得上(負責資料的人跑一次,結果寫在 docs/KR_DATA.md)。

    krdata crosscheck --n 60

- 只抽現在上市、2015 年以前就有資料的股票(Yahoo 幾乎沒有韓股已下市的資料)
- **主要比每天的漲跌幅**:兩邊都是還原價,但還原方式不一樣(Naver 會調整減資、增資,Yahoo 只調整分割),
  事件以前的價格會整段差一個固定倍數 —— 那不是錯,每天的漲跌還是一樣。漲跌差超過 0.5 個百分點才算對不上
- 最近 30 天分開算:Yahoo 最近幾天的韓股資料常常還沒定案
- 成交量:Yahoo 有調整分割、Naver 沒有,早期跟近期的比值不一樣 = 中間有分割(用來確認 Naver 的量沒還原)
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd

from . import load_kr_table
from .download import _get

YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"


def yahoo_daily(code: str, market: str, start="2006-01-01", end=None) -> pd.DataFrame:
    sym = f"{code}.{'KS' if market == 'KOSPI' else 'KQ'}"
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end or dt.date.today()).timestamp()) + 86400
    j = json.loads(_get(YAHOO.format(sym=sym), {"period1": p1, "period2": p2, "interval": "1d"}))
    res = (j.get("chart") or {}).get("result")
    if not res or "timestamp" not in res[0]:
        return pd.DataFrame(columns=["date", "y_close", "y_volume"])
    r = res[0]
    q = r["indicators"]["quote"][0]
    # Yahoo 的時間戳是當地開盤時間(UTC+9),轉回韓國日期
    d = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").normalize().tz_localize(None)
    return pd.DataFrame({"date": d, "y_close": q["close"], "y_volume": q["volume"]}).dropna(subset=["y_close"])


def run(n: int = 60, seed: int = 0, log=print) -> pd.DataFrame:
    px = load_kr_table("prices")
    sec = load_kr_table("securities")
    pool = sec[(sec["status"] == "listed") & (sec["check"] == "") & ~sec["is_spac"].astype(bool)
               & (sec["first_date"] <= pd.Timestamp("2015-01-01"))]
    pick = pool.sample(n=min(n, len(pool)), random_state=seed)
    rows = []
    for r in pick.itertuples():
        y = yahoo_daily(r.code, r.market)
        time.sleep(1.0)
        m = px[(px["code"] == r.code) & ~px["halted"].astype(bool)].merge(y, on="date")
        m = m[m["volume"] > 0]
        if len(m) < 100:
            rows.append({"code": r.code, "days": len(m)})
            continue
        m = m.sort_values("date").reset_index(drop=True)
        level = (m["close"] / m["y_close"] - 1).abs() <= 0.005
        gap = (m["close"].pct_change() - m["y_close"].pct_change()).abs()
        recent = m["date"] > m["date"].max() - pd.Timedelta(days=30)
        old = gap.notna() & ~recent
        vr = (m["y_volume"] / m["volume"]).replace([np.inf, -np.inf], np.nan)
        rows.append({"code": r.code, "market": r.market, "days": len(m),
                     "level_match": float(level.mean()),                     # 價格本身差 0.5% 以內
                     "return_match": float((gap[old] <= 0.005).mean()),     # 每天漲跌差 0.5 個百分點以內(不含最近 30 天)
                     "return_bad_days": int((gap[old] > 0.005).sum()),
                     "return_match_recent": float((gap[recent & gap.notna()] <= 0.005).mean()),
                     "vol_ratio_last": float(vr.tail(20).median()), "vol_ratio_first": float(vr.head(20).median())})
    out = pd.DataFrame(rows)
    ok = out.dropna(subset=["return_match"])
    log(f"  抽 {len(pick)} 檔,Yahoo 有資料、可以比的 {len(ok)} 檔,共 {int(ok['days'].sum()):,} 天")
    log(f"  每天漲跌差 0.5 個百分點以內(不含最近 30 天):全部 {np.average(ok['return_match'], weights=ok['days']):.2%},"
        f"逐檔中位數 {ok['return_match'].median():.2%},最差一檔 {ok['return_match'].min():.2%}({ok.loc[ok['return_match'].idxmin(), 'code']})")
    log(f"  99% 以上的天數對得上的 {int((ok['return_match'] >= 0.99).sum())} 檔;最近 30 天 {np.average(ok['return_match_recent'], weights=ok['days']):.2%}")
    log(f"  價格本身差 0.5% 以內的天數 {np.average(ok['level_match'], weights=ok['days']):.2%}(兩邊還原方式不同,這一項本來就不會一樣)")
    split = ok[(ok["vol_ratio_first"] / ok["vol_ratio_last"]) > 1.5]
    log(f"  成交量:早期跟近期的 Yahoo / Naver 比值不一樣(= 中間有分割、Naver 沒還原)的 {len(split)} 檔")
    return out
