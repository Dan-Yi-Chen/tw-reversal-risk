"""韓股資料健康檢查:`krdata check`。每一項給 OK / WARN / FAIL,有 FAIL 回 exit 1。

分兩部分:
A. build 修了什麼(列數):不是交易日的列、停牌列、開高低收對不上、切段
B. 修完之後還剩什麼 —— 檢查的是「會讓標籤或特徵算錯」的地方,不只是格式:
   - 主鍵、日期、價格本身(重複列、不是交易日、價格 ≤ 0、開高低收不一致、缺值)
   - 同一段裡還有沒有超過漲跌停的單日漲跌(應該都已經變成切點)
   - 低價股的四捨五入:還原價是整數,股價 10 元的時候跳 1 元就是 10%,會被當成碰到 ±9% 的線
   - 同一段裡缺的交易日、兩個代號的價格一模一樣(代號接錯)
   - 代號清單:沒收進價格表的原因、轉市場、代號重新使用、SPAC;已下市的比例(倖存者偏差)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .build import price_limit


def _load():
    need = [C.TIDY / f for f in ("prices.parquet", "index.parquet", "securities.parquet")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{C.TIDY} 裡沒有 {missing}。先跑 `krdata build`,或 `krdata import-data 檔案.zip`")
    return (pd.read_parquet(need[0]), pd.read_parquet(need[1]), pd.read_parquet(need[2]))


def run(log=print) -> list[dict]:
    px, idx, sec = _load()
    out: list[dict] = []

    def add(level, name, result, detail=""):
        out.append({"level": level, "check": name, "result": result, "detail": detail})

    n = len(px)
    live = ~px["halted"].astype(bool)
    seg_id = px["code"] + "#" + px["segment"].astype(str)
    g = px.groupby(seg_id, sort=False)
    prev = g["close"].shift()

    # ---- A. build 修了什麼
    meta = C.META / "build.json"
    fixed = json.loads(meta.read_text(encoding="utf-8")).get("fixed", {}) if meta.exists() else {}
    nseg = int(seg_id.nunique())
    if not fixed:                                       # 沒有 build.json(例如手動複製的資料):從資料本身推得出來的先補上
        bad = px["ohlc_fixed"].astype(bool) & px["open"].isna() & live
        fixed = {"ohlc_bad": int(bad.sum()), "ohlc_rounding": int((px["ohlc_fixed"].astype(bool) & ~bad).sum()),
                 "cut_price_jump": int((px.groupby("code")["segment"].diff() > 0).sum())}
    add("OK", "build 修正:不是交易日的列(刪掉)",
        f"{fixed['not_trading_day']:,} 列" if "not_trading_day" in fixed else "(沒有 _meta/build.json,不知道)")
    add("OK", "build 修正:停牌列(開高低改成空值、收盤延用前一天)",
        f"{int((~live).sum()):,} 列({(~live).mean():.2%})", "算報酬、波動度時,停牌日的收盤是延用的,不是真的成交價")
    add("OK", "build 修正:開高低收對不上", f"四捨五入(差 ≤ 1%,補齊最高最低){fixed.get('ohlc_rounding', 0):,} 列、"
        f"錯值(差 > 1%,開高低改成空值){fixed.get('ohlc_bad', 0):,} 列;共 {int(px['ohlc_fixed'].sum()):,} 列({px['ohlc_fixed'].mean():.2%})")
    add("OK", "build 切段:價格接不起來的地方", f"超過漲跌停 {fixed.get('cut_price_jump', 0):,} 處、超過 {30} 天沒有資料 "
        f"{fixed.get('cut_gap', 0):,} 處 → {px['code'].nunique():,} 檔切成 {nseg:,} 段",
        "load_kr_prices 預設每一段當成一檔;照論文原始資料比對時用 split_segments=False")

    # ---- B. 修完之後
    dup = int(px.duplicated(["code", "date"]).sum())
    add("FAIL" if dup else "OK", "主鍵 (code, date) 不重複", f"重複 {dup:,} 列")
    cal = set(idx["date"])
    off = int((~px["date"].isin(cal)).sum())
    weekend = int((px["date"].dt.dayofweek >= 5).sum())
    add("FAIL" if off or weekend else "OK", "日期都是交易日(KOSPI、KOSDAQ 指數有資料的日子)", f"不是交易日 {off:,} 列、週末 {weekend:,} 列")

    bad_close = int((px["close"] <= 0).sum())
    left_zero = int((px.loc[live, ["open", "high", "low"]] <= 0).any(axis=1).sum())
    add("FAIL" if bad_close or left_zero else "OK", "價格都 > 0", f"收盤 ≤ 0:{bad_close:,} 列;非停牌列開高低 ≤ 0:{left_zero:,} 列")
    p = px[live & ~px["ohlc_fixed"].astype(bool)]
    incons = int(((p["low"] > p[["open", "close"]].min(axis=1)) | (p["high"] < p[["open", "close"]].max(axis=1))).sum())
    add("FAIL" if incons else "OK", "開高低收一致(低 ≤ 開、收 ≤ 高)", f"不一致 {incons:,} 列")
    hole = live & px[["close", "volume"]].isna().any(axis=1)
    no_hl = live & px[["open", "high", "low"]].isna().any(axis=1)
    add("WARN" if hole.sum() else "OK", "非停牌列有收盤和成交量", f"缺 {int(hole.sum()):,} 列;開高低是空值(錯值改的){int(no_hl.sum()):,} 列")

    mkt = px["code"].map(sec.set_index("code")["market"])
    ret = px["close"] / prev - 1
    over = prev.notna() & live & (ret.abs() > price_limit(px["date"], mkt) + 0.005 + 1 / prev)
    add("FAIL" if over.sum() else "OK", "同一段裡沒有超過漲跌停的單日漲跌", f"{int(over.sum()):,} 列")
    big = live & prev.notna() & (ret.abs() > 0.25)
    add("OK", "單日漲跌超過 ±25% 的列(2015-06-15 以後漲跌停是 ±30%,這些多半是真的)",
        f"{int(big.sum()):,} 列({big.mean():.3%})")

    small = live & (px["close"] < 100)
    tick = live & prev.notna() & (prev < 20) & ((px["high"] / prev - 1 >= 0.09) | (px["low"] / prev - 1 <= -0.09))
    add("WARN" if tick.sum() else "OK", "低價股的四捨五入(還原價是整數)",
        f"收盤 < 100 元 {int(small.sum()):,} 列({small.mean():.2%});前一天收盤 < 20 元、當天最高或最低碰到 ±9% 的 {int(tick.sum()):,} 列",
        "論文的標籤看 ±9%,這些可能只是跳了 1~2 元;要濾就在樣本那一層濾(預測日收盤太低的不要),不要刪價格表的列")

    cal_s = pd.Series(sorted(cal))
    pos = pd.Series(np.arange(len(cal_s)), index=cal_s)
    i = px["date"].map(pos)
    gi = i.groupby(seg_id, sort=False)
    missing = (gi.max() - gi.min() + 1 - gi.size()).clip(lower=0)
    add("WARN" if missing.sum() > n * 0.001 else "OK", "同一段裡沒有缺交易日",
        f"缺 {int(missing.sum()):,} 天({missing.sum() / n:.3%})、{int((missing > 0).sum()):,} 段有缺",
        "; ".join(f"{c} 缺 {int(v)} 天" for c, v in missing[missing > 0].sort_values(ascending=False).head(5).items()))

    sig = px.groupby("code").apply(lambda d: hash((d["date"].to_numpy().tobytes(), d["close"].to_numpy().tobytes(),
                                                   d["volume"].to_numpy().tobytes())), include_groups=False)
    same = sig[sig.duplicated(keep=False)]
    add("FAIL" if len(same) else "OK", "沒有兩個代號的價格完全一樣", f"{len(same):,} 個代號重複", ", ".join(same.index[:6]))

    exc = sec.loc[sec["check"] != "", "check"].value_counts()
    add("OK", "代號清單", f"現在上市 {int((sec['status'] == 'listed').sum()):,}、已下市 {int((sec['status'] == 'delisted').sum()):,};"
        f"收進價格表 {px['code'].nunique():,} 檔;KOSDAQ 轉 KOSPI {int(sec['moved_from'].notna().sum()):,} 家;"
        f"SPAC {int(sec['is_spac'].sum()):,} 檔",
        "沒收進:" + ("、".join(f"{k} {v}" for k, v in exc.items()) if len(exc) else "無"))
    reused = sec[sec["note"] != ""]
    add("WARN" if len(reused) else "OK", "代號重新使用(舊公司的價格拿不到)", f"{len(reused):,} 個代號",
        "; ".join(reused["code"].head(6)))
    d = sec[(sec["status"] == "delisted") & (sec["check"] == "")]
    gap = (pd.to_datetime(d["delist_date"]) - pd.to_datetime(d["last_date"])).dt.days
    add("OK", "已下市的代號:最後交易日 → 下市日", f"中位數 {gap.median():.0f} 天,90% 在 {gap.quantile(0.9):.0f} 天內(共 {len(d):,} 檔)")

    per_day = px[live].groupby("date")["code"].nunique()
    yearly = per_day.groupby(per_day.index.year).mean().round(0).astype(int)
    drops = per_day[per_day < per_day.rolling(20, min_periods=5).median() * 0.9]
    add("WARN" if len(drops) else "OK", "每天有交易的檔數沒有突然掉下來(比前 20 天中位數少 10% 以上)",
        f"{len(drops):,} 天" + (f"({', '.join(str(x.date()) for x in drops.index[:5])})" if len(drops) else ""),
        "每年平均:" + "、".join(f"{y} {v:,}" for y, v in yearly.items()))
    gone = px["code"].map(sec.set_index("code")["status"]).eq("delisted")
    share = gone[live].groupby(px.loc[live, "date"].dt.year).mean()
    add("OK", "已下市股票占的比例(沒有倖存者偏差的話,越早期越高)",
        "、".join(f"{y} {v:.0%}" for y, v in share.items() if y % 3 == 0 or y == share.index.max()))

    last = px["date"].max()
    add("FAIL" if last > pd.Timestamp(C.CONSISTENT_UNTIL) else "OK", "最後一天(只收到收盤價跟交易所一致的最後一天)",
        f"{last.date()}(指數 {idx['date'].max().date()};上限 {C.CONSISTENT_UNTIL},之後 Naver 改成含 Nextrade 的整合價)")
    add("OK", "成交量沒有還原", "Naver 的 volume 是當時的股數:股票分割那天會跳一階。量比、MFI、CMF 這類跨日比較的量能特徵要小心")

    w = max(len(r["check"]) for r in out)
    for r in out:
        log(f"  [{r['level']:4s}] {r['check']:<{w}}  {r['result']}")
        if r["detail"]:
            log(f"         {'':<{w}}  {r['detail']}")
    return out
