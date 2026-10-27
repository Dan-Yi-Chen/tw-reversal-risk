"""原始檔 → 整理好的表格(data/kr/tidy/)。不連網,砍掉 tidy/ 重跑會得到一模一樣的結果。

- prices.parquet:每檔每天一列。code, date, open, high, low, close, volume, halted, ohlc_fixed, segment
  - 開高低收是 Naver 的還原價(分割、增資已調整);volume 是股數,**沒有還原**(分割那天會跳一階)
  - 整理時修的(每一項的列數記在 _meta/build.json,`krdata check` 也會印):
    1. 不是交易日的列刪掉(以 KOSPI、KOSDAQ 指數有資料的日子為準)。例:2002-03-01 是國定假日,
       Naver 卻有幾檔在那天有一列「沒還原」的價格,前後一天就算出幾萬倍的漲跌
    2. 停牌日 Naver 給開高低 0、收盤延用前一天:開高低改成空值、halted = True(收盤照留)。
       不改的話,看最低價的標籤(論文的三道線)會把 0 當成跌破停損線
    3. 開高低收對不上(收盤比最高價高、開盤比最低價低):還原價是四捨五入成整數的,差 1% 以內是四捨五入 →
       最高、最低價補到包住開盤和收盤;差超過 1% 是錯值 → 開高低改成空值。兩種都記 ohlc_fixed = True
    4. segment:同一個代號裡,價格接不起來的地方切成不同段(從 0 開始數)。切點有兩種:
       - 超過漲跌停的單日漲跌(上市第一天除外)—— 多半是 Naver 沒還原到的減資,或停牌後重新定價
       - 超過 30 天沒有任何一列(停牌日 Naver 也有列,所以這是真的不在市場上,常見是代號給了另一家公司)
       `load_kr_prices` 預設把每一段當成一檔股票,標籤和特徵的視窗就不會跨過切點
  - 只收驗證過的代號(見 securities 的 check),只收到 config.CONSISTENT_UNTIL(2026-09-11)為止:
    之後 Naver 的收盤改成含 Nextrade 的整合價,跟交易所的收盤對不上
- index.parquet:KOSPI、KOSDAQ 指數(code 就是 "KOSPI"、"KOSDAQ")
- securities.parquet:每個代號一列(現在上市 + 已下市)。
  - status = listed / delisted;moved_from = 從哪個市場轉過來(KOSDAQ 轉 KOSPI 時 KIND 會記一筆「下市」,其實一直在交易)
  - check = 空字串才收進 prices;note = 只是提醒,不影響
"""
from __future__ import annotations

import datetime as dt
import gzip
import json

import numpy as np
import pandas as pd

from . import config as C
from . import parse

TRANSFER_DAYS = 30      # 下市日之前 30 天就有價格 = 一直在交易(轉市場),不是代號被重新使用
DELIST_WINDOW = 60      # 已下市的代號:Naver 最後一天要落在下市日前 60 天 ~ 後 7 天之間
ROUNDING = 0.01         # 開高低收對不上 1% 以內 = 四捨五入
GAP_DAYS = 30           # 超過 30 天沒有任何一列 = 不在市場上,切段
LIMIT_30 = pd.Timestamp("2015-06-15")
KOSDAQ_15 = pd.Timestamp("2005-03-28")


def price_limit(dates: pd.Series, market: pd.Series) -> np.ndarray:
    """漲跌停幅度:KOSPI ±15%、KOSDAQ 2005-03-28 以前 ±12%;2015-06-15 起都是 ±30%。"""
    lim = np.where(dates >= LIMIT_30, 0.30, 0.15)
    return np.where((np.asarray(market) == "KOSDAQ") & (dates < KOSDAQ_15), 0.12, lim)


def _read_naver(code: str) -> pd.DataFrame:
    p = C.RAW_NAVER / f"{code}.txt.gz"
    if not p.exists():
        return pd.DataFrame(columns=["code", *parse.NAVER_COLS])
    return parse.naver_daily(gzip.decompress(p.read_bytes()).decode("utf-8", errors="replace"), code)


def clean_prices(px: pd.DataFrame, calendar=None, markets: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """修上面說的 1~4,回傳 (表, 每一項修了幾列)。calendar 是 None 時(指數)只做停牌那一項。
    markets = {代號: KOSPI / KOSDAQ},決定漲跌停幅度。"""
    px = px.drop(columns=["foreign_ratio"]).sort_values(["code", "date"]).reset_index(drop=True)
    fixed = {"rows_raw": len(px)}
    if calendar is not None:
        off = ~px["date"].isin(calendar)
        fixed["not_trading_day"] = int(off.sum())
        px = px[~off].reset_index(drop=True)
    halted = (px[["open", "high", "low"]] <= 0).any(axis=1)
    px.loc[halted, ["open", "high", "low"]] = np.nan
    px["halted"] = halted.astype("boolean")
    fixed["halted"] = int(halted.sum())
    if calendar is None:
        return px, fixed

    hi_need, lo_need = px[["open", "close"]].max(axis=1), px[["open", "close"]].min(axis=1)
    miss = np.maximum((hi_need - px["high"]) / px["high"], (px["low"] - lo_need) / px["low"]).fillna(0)
    small, gross = (miss > 0) & (miss <= ROUNDING), miss > ROUNDING
    px.loc[small, "high"] = np.maximum(px.loc[small, "high"], hi_need[small])
    px.loc[small, "low"] = np.minimum(px.loc[small, "low"], lo_need[small])
    px.loc[gross, ["open", "high", "low"]] = np.nan
    px["ohlc_fixed"] = (small | gross).astype("boolean")
    fixed["ohlc_rounding"], fixed["ohlc_bad"] = int(small.sum()), int(gross.sum())

    g = px.groupby("code", sort=False)
    prev = g["close"].shift()
    jump = prev.notna() & ~halted & ((px["close"] / prev - 1).abs() > price_limit(px["date"], px["code"].map(markets)) + 0.005 + 1 / prev)
    away = g["date"].diff().dt.days > GAP_DAYS
    px["segment"] = (jump | away).groupby(px["code"], sort=False).cumsum().astype("int16")
    fixed["cut_price_jump"], fixed["cut_gap"] = int(jump.sum()), int((away & ~jump).sum())
    return px, fixed


def classify(listed: pd.DataFrame, gone: pd.DataFrame, span: pd.DataFrame) -> pd.DataFrame:
    """每個代號一列,決定收不收進價格表。span = 每個代號 Naver 的列數、第一天、最後一天。"""
    gone = gone[gone["market"].isin(C.KEEP_MARKETS)].sort_values("delist_date").drop_duplicates("code", keep="last")
    span = span.set_index("code")

    def info(code):
        if code in span.index:
            s = span.loc[code]
            return {"n_rows": int(s["n_rows"]), "first_date": s["first_date"], "last_date": s["last_date"]}
        return {"n_rows": 0, "first_date": pd.NaT, "last_date": pd.NaT}

    rows = []
    for r in listed.to_dict("records"):
        i, old = info(r["code"]), gone[gone["code"] == r["code"]]
        moved, note = None, ""
        if len(old):
            out_day = pd.Timestamp(old["delist_date"].iloc[0])
            if i["n_rows"] and i["first_date"] < out_day - dt.timedelta(days=TRANSFER_DAYS):
                moved = old["market"].iloc[0]
            else:
                note = f"代號曾被已下市的公司用過({old['name'].iloc[0]},{old['delist_date'].iloc[0]} 下市,沒有它的價格)"
        rows.append({**r, **i, "status": "listed", "delist_date": None, "delist_reason": None, "moved_from": moved,
                     "check": "" if i["n_rows"] else "Naver 沒有資料", "note": note})
    for r in gone[~gone["code"].isin(set(listed["code"]))].to_dict("records"):
        i = info(r["code"])
        out_day = pd.Timestamp(r["delist_date"])
        if not i["n_rows"]:
            check = "Naver 沒有資料"
        elif i["last_date"] < out_day - dt.timedelta(days=DELIST_WINDOW):
            check = "最後交易日離下市日太遠(代號可能對錯)"
        elif i["last_date"] > out_day + dt.timedelta(days=7):
            check = "下市日之後還有資料(代號可能對錯)"
        else:
            check = ""
        rows.append({**r, **i, "status": "delisted", "moved_from": None, "check": check, "note": "",
                     "list_date": None, "sector": None, "product": None})
    sec = pd.DataFrame(rows)
    text = sec["name"].fillna("") + " " + sec["product"].fillna("")
    sec["is_spac"] = text.str.contains("기업인수목적|스팩", regex=True).astype("boolean")
    cols = ["code", "name", "market", "status", "list_date", "delist_date", "delist_reason", "moved_from",
            "sector", "product", "is_spac", "n_rows", "first_date", "last_date", "check", "note", "company_code"]
    return sec.reindex(columns=cols).sort_values("code").reset_index(drop=True)


def build(log=print) -> dict:
    C.ensure_dirs()
    listed = pd.concat([parse.kind_listed((C.RAW_KIND / f"listed_{m}.html").read_bytes().decode("euc-kr", errors="replace"), m)
                        for m in C.KEEP_MARKETS], ignore_index=True)
    gone = parse.kind_delisted((C.RAW_KIND / "delisted.html").read_bytes().decode("utf-8", errors="replace"))
    codes = sorted(set(listed["code"]) | set(gone.loc[gone["market"].isin(C.KEEP_MARKETS), "code"]))
    frames = [_read_naver(c) for c in codes]
    px = pd.concat([f for f in frames if len(f)], ignore_index=True)
    span = px.groupby("code")["date"].agg(n_rows="size", first_date="min", last_date="max").reset_index()
    sec = classify(listed, gone, span)
    keep = set(sec.loc[sec["check"] == "", "code"])
    until = pd.Timestamp(C.CONSISTENT_UNTIL)                  # 之後 Naver 改成整合價(見 config)
    idx, _ = clean_prices(pd.concat([_read_naver(c) for c in C.INDEXES], ignore_index=True))
    idx = idx[idx["date"] <= until].reset_index(drop=True)
    after = int((px["date"] > until).sum())
    px = px[px["code"].isin(keep) & (px["date"] <= until)]
    px, fixed = clean_prices(px, calendar=set(idx["date"]), markets=sec.set_index("code")["market"].to_dict())
    fixed["after_consistent_until"] = after

    px.to_parquet(C.TIDY / "prices.parquet", index=False)
    idx.to_parquet(C.TIDY / "index.parquet", index=False)
    sec.to_parquet(C.TIDY / "securities.parquet", index=False)
    summary = {"prices_rows": len(px), "prices_codes": int(px["code"].nunique()),
               "first_date": str(px["date"].min().date()), "last_date": str(px["date"].max().date()),
               "securities": sec["status"].value_counts().to_dict(),
               "excluded": sec.loc[sec["check"] != "", "check"].value_counts().to_dict(), "fixed": fixed,
               "segments": int(px.groupby("code")["segment"].max().sum()) + int(px["code"].nunique())}
    (C.META / "build.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  價格 {summary['prices_rows']:,} 列、{summary['prices_codes']:,} 檔,{summary['first_date']} ~ {summary['last_date']}")
    log(f"  代號:{summary['securities']};沒收進價格表:{summary['excluded'] or '無'}")
    log(f"  修正:{fixed};切成 {summary['segments']:,} 段")
    return summary
