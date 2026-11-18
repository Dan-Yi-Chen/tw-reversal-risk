"""外部市場資料 —— 台股／韓股／美股指數、VIX、黃金、油價、匯率、美債殖利率,每個序列每天一個值。

    from twdata import load_market, market_asof
    mk = load_market()                                 # 長表:series, date, open, high, low, close, usable_from, unit, source
    ctx = market_asof(lab["date"], ["VIX", "SP500"])   # 每個台股日期收盤後「已經知道」的最新值

## 🔴 時間對齊:合併一律用 `usable_from`,不要用 `date`

我們在台股 D 日收盤後(融資融券公布後)做預測。那個時間點:
- 台股(13:30 收)、韓股(台灣時間 14:30 收)D 日的收盤**已經知道** → `usable_from = date`
- 美股、VIX、油價、黃金、匯率、美債:紐約 D 日收盤是**台灣時間 D+1 清晨**,D 日晚上還不知道
  → `usable_from = date + 1 天`。台股 D 日只能用美國 D−1(含)以前的值。
直接拿 `date` 合併,美國那幾欄就偷看了台股收盤後一整晚的美股 —— 最容易犯、也最難發現的前視。
`market_asof` 已經照 `usable_from` 對好;超過 10 天沒有新值就給空值,不拿很久以前的值充數。

## 序列

| 序列 | 內容 | 單位 | 來源 | 台股哪天可以用 |
|---|---|---|---|---|
| TAIEX | 加權指數 | 點 | FinMind(彙整自證交所;建置時逐日跟證交所官方歷史比對) | 當天 |
| TPEX | 櫃買指數 | 點 | FinMind(彙整自櫃買中心) | 當天 |
| KOSPI、KOSDAQ | 韓國綜合指數、KOSDAQ 指數 | 點 | Naver 金融(跟韓股資料包同一個來源) | 當天 |
| SP500、NASDAQ、SOX | S&P 500、那斯達克綜合、費城半導體 | 點 | FinMind(美股資料) | 隔天 |
| VIX | 恐慌指數 | 點 | Cboe 官方歷史檔 | 隔天 |
| GOLD | 黃金(SPDR 黃金 ETF GLD 收盤,追蹤倫敦金價) | 美元/股 | FinMind(美股資料) | 隔天 |
| WTI、BRENT | 原油現貨 | 美元/桶 | FRED(資料來自美國能源資訊署 EIA) | 隔天 |
| USDTWD | 美元兌新台幣(紐約中午買入匯率) | 新台幣/美元 | FRED(聯準會 H.10) | 隔天 |
| UST10Y | 美國 10 年期公債殖利率 | % | FRED(美國財政部) | 隔天 |

這是長表,每個序列的單位不一樣,所以單位放在 `unit` 欄,不在欄名裡。WTI 在 2020-04-20 是負的(−36.98),是真的。

## 怎麼確認是乾淨的

`build_market` 會擋下:同一天兩筆、收盤空值或 ≤ 0(WTI 例外)、開高低收對不起來(改成空值,收盤留著)。
另外抓幾個**別的來源**交叉比對(`cross_check`,結果寫進 `_meta/market_cross_check.json`):
VIX 對 FinMind 與 FRED、S&P 500 與那斯達克對 FRED、加權指數對證交所官方歷史、KOSPI 與 KOSDAQ 對 Yahoo、
黃金對另一檔金價 ETF(IAU)的每日漲跌。

黃金不用 FinMind 的 GoldPrice:2018 年起變成每 5 分鐘一筆,2020-12 ~ 2021 還混了 47~48 美元的值(實測)。
FRED 的倫敦金價 2022 年停了、LBMA 的檔案擋程式抓,所以用追蹤倫敦金價的 GLD(每年約少 0.4% 管理費)。
"""
from __future__ import annotations

import datetime as dt
import io
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .net import FetchError, get_bytes, get_json, load_gz_json, polite_sleep, save_gz_json

MAX_AGE_DAYS = 10                     # market_asof:超過這麼多天沒有新值就給空值


@dataclass(frozen=True)
class Series:
    name: str
    desc: str
    unit: str
    session: str                      # "TW" / "KR":當天收盤後可用;"US":隔天才可用
    source: str                       # finmind_tw / finmind_us / fred / cboe / naver(yahoo、twse 只用在交叉比對)
    source_id: str = ""


SERIES: tuple[Series, ...] = (
    Series("TAIEX", "加權指數", "點", "TW", "finmind_tw", "TAIEX"),
    Series("TPEX", "櫃買指數", "點", "TW", "finmind_tw", "TPEx"),
    Series("KOSPI", "韓國綜合指數", "點", "KR", "naver", "KOSPI"),
    Series("KOSDAQ", "韓國 KOSDAQ 指數", "點", "KR", "naver", "KOSDAQ"),
    Series("SP500", "S&P 500", "點", "US", "finmind_us", "^GSPC"),
    Series("NASDAQ", "那斯達克綜合指數", "點", "US", "finmind_us", "^IXIC"),
    Series("SOX", "費城半導體指數", "點", "US", "finmind_us", "^SOX"),
    Series("VIX", "VIX 恐慌指數", "點", "US", "cboe", "VIX"),
    Series("GOLD", "黃金(SPDR 黃金 ETF GLD 收盤,追蹤倫敦金價)", "美元/股", "US", "finmind_us", "GLD"),
    Series("WTI", "WTI 原油現貨", "美元/桶", "US", "fred", "DCOILWTICO"),
    Series("BRENT", "布蘭特原油現貨", "美元/桶", "US", "fred", "DCOILBRENTEU"),
    Series("USDTWD", "美元兌新台幣(紐約中午買入匯率)", "新台幣/美元", "US", "fred", "DEXTAUS"),
    Series("UST10Y", "美國 10 年期公債殖利率", "%", "US", "fred", "DGS10"),
)
BY_NAME = {s.name: s for s in SERIES}
NEGATIVE_OK = {"WTI"}                 # 2020-04-20 期貨轉倉,現貨價真的是負的

# 交叉比對用的其他來源:(序列, 來源, 代號, 比法, 容許差)。只寫進 raw/,不進 tidy。
CHECKS: tuple[tuple[str, str, str, str, float], ...] = (
    ("VIX", "finmind_us", "^VIX", "close", 0.011),
    ("VIX", "fred", "VIXCLS", "close", 0.011),
    ("SP500", "fred", "SP500", "close", 0.011),
    ("NASDAQ", "fred", "NASDAQCOM", "close", 0.011),
    ("GOLD", "yahoo", "IAU", "returns", 0.0),           # 另一檔追蹤金價的 ETF;期貨 GC=F 的日期會錯位,不用
    ("TAIEX", "twse", "MI_5MINS_HIST", "ohlc", 0.006),
    ("KOSPI", "yahoo", "^KS11", "close", 0.011),
    ("KOSDAQ", "yahoo", "^KQ11", "close", 0.011),
)

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
CBOE_VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
NAVER = "https://api.finance.naver.com/siseJson.naver"
TWSE_TAIEX = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"     # 只拿來交叉比對


def _raw_path(name: str, source: str = "", source_id: str = ""):
    tag = name if not source else f"check_{name}_{source}_{source_id.strip('^')}"
    return C.RAW_MARKET / f"{tag}.json.gz"


# ──────────────────────────── 抓 → raw/market/ ────────────────────────────
def _fetch_one(source: str, source_id: str, start: dt.date, end: dt.date) -> tuple[str, object, str]:
    """回傳 (格式, 原始內容, 出處說明)。抓不到或形狀不對就丟 FetchError。"""
    s, e = start.isoformat(), end.isoformat()
    if source.startswith("finmind"):
        from . import finmind_source
        dl = finmind_source._loader()
        try:
            if source == "finmind_tw":
                d = dl.taiwan_stock_daily(stock_id=source_id, start_date=s, end_date=e)
            else:
                d = dl.us_stock_price(stock_id=source_id, start_date=s, end_date=e)
        except Exception as ex:                  # 額度用完要講清楚,不要當成「沒資料」
            raise FetchError(f"FinMind {source} {source_id} 抓取失敗(額度用完就等一小時再跑): "
                             f"{type(ex).__name__}: {str(ex)[:160]}") from ex
        if d is None or len(d) == 0:
            raise FetchError(f"FinMind {source} {source_id} {s}~{e} 沒有資料")
        return source, d.to_dict("records"), f"FinMind {source} {source_id}"
    if source == "fred":
        url = f"{FRED}?id={source_id}&cosd={s}&coed={e}"
        text = get_bytes(url).decode("utf-8")
        if not text.startswith(("observation_date,", "DATE,")) or source_id not in text.splitlines()[0]:
            raise FetchError(f"FRED {source_id} 回應不是 CSV:{text[:120]!r}")
        return "fred", text, url
    if source == "cboe":
        text = get_bytes(CBOE_VIX).decode("utf-8")
        if not text.startswith("DATE,OPEN,HIGH,LOW,CLOSE"):
            raise FetchError(f"Cboe VIX 歷史檔格式變了:{text[:120]!r}")
        return "cboe", text, CBOE_VIX
    if source == "naver":
        url = (f"{NAVER}?symbol={source_id}&requestType=1&startTime={s.replace('-', '')}"
               f"&endTime={e.replace('-', '')}&timeframe=day")
        raw = get_bytes(url)
        text = raw.decode("utf-8", errors="replace")
        if "날짜" not in text[:300]:
            raise FetchError(f"Naver {source_id} 回應不是日 K 格式:{text[:120]!r}")
        return "naver", text, url
    if source == "yahoo":
        p1 = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp())
        p2 = int(dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc).timestamp()) + 86400
        url = f"{YAHOO}{source_id.replace('^', '%5E')}?period1={p1}&period2={p2}&interval=1d"
        j = get_json(url, expect_keys=("chart",))
        res = (j["chart"].get("result") or [None])[0]
        if not res or not res.get("timestamp"):
            raise FetchError(f"Yahoo {source_id} 沒有資料:{str(j['chart'].get('error'))[:120]}")
        off = int(res["meta"].get("gmtoffset", 0))          # 時間戳記換成交易所當地的日期
        q = res["indicators"]["quote"][0]
        rows = [{"date": dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date().isoformat(),
                 "open": o, "high": h, "low": lo, "close": c}
                for t, o, h, lo, c in zip(res["timestamp"], q["open"], q["high"], q["low"], q["close"])]
        return "yahoo", rows, url
    if source == "twse":
        rows, month = [], dt.date(start.year, start.month, 1)
        while month <= end:
            url = f"{TWSE_TAIEX}?date={month:%Y%m}01&response=json"
            j = get_json(url, expect_keys=("stat",))
            if j.get("stat") != "OK" or not j.get("data"):
                raise FetchError(f"證交所加權指數歷史 {month:%Y-%m} 沒有資料:stat={j.get('stat')!r}")
            if j.get("fields", [None])[0] != "日期" or len(j["fields"]) != 5:
                raise FetchError(f"證交所加權指數歷史欄位變了:{j.get('fields')}")
            rows += j["data"]
            month = (month + dt.timedelta(days=32)).replace(day=1)
            polite_sleep()
        return "twse", rows, TWSE_TAIEX
    raise ValueError(f"不認得的來源 {source}")


def _covered(p, start: dt.date, end: dt.date, source: str, source_id: str) -> bool:
    """已經抓過、期間涵蓋、而且是同一個來源(改了來源就要重抓)。"""
    if not p.exists():
        return False
    blob = load_gz_json(p)
    return (blob.get("source") == source and blob.get("source_id") == source_id
            and blob.get("start", "9999") <= start.isoformat() and blob.get("end", "") >= end.isoformat())


def fetch_range(start: dt.date, end: dt.date, *, force: bool = False, skip_sources=(), log=print) -> dict:
    """抓全部序列＋交叉比對用的來源。已經涵蓋這段期間的跳過(可續跑)。

    `skip_sources`:這次先不抓的來源,例如 `("twse",)`(證交所正被別的抓取程式用,不要同時打)。
    """
    C.RAW_MARKET.mkdir(parents=True, exist_ok=True)
    todo = [(s.name, s.source, s.source_id, _raw_path(s.name)) for s in SERIES]
    todo += [(n, src, sid, _raw_path(n, src, sid)) for n, src, sid, _, _ in CHECKS]
    stats = {"fetched": 0, "skipped": 0}
    for name, src, sid, p in todo:
        if src in skip_sources:
            continue
        if not force and _covered(p, start, end, src, sid):
            stats["skipped"] += 1
            continue
        fmt, payload, origin = _fetch_one(src, sid, start, end)
        save_gz_json(p, {"series": name, "source": src, "source_id": sid, "format": fmt,
                         "start": start.isoformat(), "end": end.isoformat(), "origin": origin,
                         "fetched_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                         "payload": payload})
        n = len(payload) if isinstance(payload, list) else payload.count("\n")
        log(f"  [外部] {p.name}:{n:,} 列({origin.split('?')[0]})")
        stats["fetched"] += 1
        if src in ("fred", "cboe", "naver", "yahoo"):
            polite_sleep()
    return stats


# ──────────────────────────── raw → tidy ────────────────────────────
def _parse(blob: dict) -> pd.DataFrame:
    """raw 一個檔 → date, open, high, low, close(只留資料本身,還沒清)。"""
    fmt, pay = blob["format"], blob["payload"]
    if fmt == "finmind_tw":
        d = pd.DataFrame(pay).rename(columns={"max": "high", "min": "low"})
    elif fmt == "finmind_us":
        d = pd.DataFrame(pay).rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close"})
    elif fmt == "yahoo":
        d = pd.DataFrame(pay)
    elif fmt == "fred":
        d = pd.read_csv(io.StringIO(pay), dtype=str)
        d.columns = ["date", "close"]
        d["close"] = pd.to_numeric(d["close"], errors="coerce")        # 假日是 "." 或空白
    elif fmt == "cboe":
        d = pd.read_csv(io.StringIO(pay)).rename(columns=str.lower)
        d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    elif fmt == "naver":
        from krdata.parse import naver_daily          # 跟韓股資料包同一支解析,不另寫一份
        d = naver_daily(pay, blob["source_id"])
    elif fmt == "twse":
        d = pd.DataFrame(pay, columns=["date", "open", "high", "low", "close"])
        roc = d["date"].str.split("/", expand=True).astype(int)
        d["date"] = pd.to_datetime(dict(year=roc[0] + 1911, month=roc[1], day=roc[2]))
        for c in ("open", "high", "low", "close"):
            d[c] = pd.to_numeric(d[c].str.replace(",", ""), errors="coerce")
    else:
        raise ValueError(f"不認得的 raw 格式 {fmt}")
    d["date"] = pd.to_datetime(d["date"], format="ISO8601")      # 只有日期、或日期＋時間都讀得進來
    intraday = d["date"] != d["date"].dt.normalize()
    if intraday.any():                # 混了盤中報價(例:FinMind GoldPrice 2018 起每 5 分鐘一筆)就不是日資料
        raise ValueError(f"[外部 {blob['series']}] {blob['source']}:{blob['source_id']} 有 {int(intraday.sum()):,} 筆"
                         f"帶時間的報價,不是日資料(例:{d.loc[intraday, 'date'].iloc[0]})")
    for c in ("open", "high", "low", "close"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    lo, hi = pd.Timestamp(blob["start"]), pd.Timestamp(blob["end"])
    d = d.loc[d["date"].between(lo, hi), ["date", "open", "high", "low", "close"]]
    return d.sort_values("date").reset_index(drop=True)


def _clean(name: str, d: pd.DataFrame, log=print) -> pd.DataFrame:
    s = BY_NAME[name]
    d = d.loc[d["close"].notna()].copy()
    dup = d["date"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"[外部 {name}] 同一天有兩筆:{sorted(d.loc[dup, 'date'].dt.date.unique())[:5]}")
    bad = d["close"].le(0) if name not in NEGATIVE_OK else pd.Series(False, index=d.index)
    if bad.any():
        raise ValueError(f"[外部 {name}] 收盤 ≤ 0:{d.loc[bad, ['date', 'close']].head().to_dict('records')}")
    ohlc = d[["open", "high", "low"]].notna().all(axis=1)
    if ohlc.any():
        o, h, l, c = (d[k] for k in ("open", "high", "low", "close"))
        lo_ok = l <= np.minimum(o, c) * (1 + 1e-4)
        hi_ok = h >= np.maximum(o, c) * (1 - 1e-4)
        broken = ohlc & ~(lo_ok & hi_ok & (l > 0))
        broken |= d[["open", "high", "low"]].le(0).any(axis=1)
        if broken.any():
            log(f"  [外部 {name}] {int(broken.sum()):,} 天開高低收對不起來 → 開高低改空值、收盤留著")
            d.loc[broken, ["open", "high", "low"]] = np.nan
    d.insert(0, "series", name)
    lag = pd.Timedelta(0 if s.session in ("TW", "KR") else 1, unit="D")
    d["usable_from"] = d["date"] + lag
    d["unit"], d["source"] = s.unit, f"{s.source.split('_')[0]}:{s.source_id}"
    return d


def build_market(log=print) -> pd.DataFrame:
    """raw/market/ → 長表。沒有 raw 就回空表(還沒抓)。"""
    cols = ["series", "date", "open", "high", "low", "close", "usable_from", "unit", "source"]
    if not C.RAW_MARKET.is_dir() or not any(C.RAW_MARKET.glob("*.json.gz")):
        return pd.DataFrame(columns=cols)
    parsed = {s.name: _parse(load_gz_json(_raw_path(s.name))) for s in SERIES if _raw_path(s.name).exists()}
    missing = [s.name for s in SERIES if s.name not in parsed]
    if missing:
        raise FileNotFoundError(f"外部資料缺 {missing} 的原始檔,先跑 `twdata market`")
    out = pd.concat([_clean(n, d, log=log) for n, d in parsed.items()], ignore_index=True)
    out = out[cols].sort_values(["series", "date"]).reset_index(drop=True)
    try:
        cross_check(out, log=log)
    except Exception as e:                        # 比對失敗不擋 build,但要講
        log(f"  ⚠️  外部資料交叉比對沒跑完:{type(e).__name__}: {e}")
    return out


def cross_check(mk: pd.DataFrame, log=print) -> dict:
    """主要來源 vs 其他來源,結果寫進 _meta/market_cross_check.json。只讀 raw,不連網。"""
    res = {}
    for name, src, sid, how, tol in CHECKS:
        p = _raw_path(name, src, sid)
        if not p.exists():
            continue
        key = f"{name} vs {src}:{sid}"
        alt = _parse(load_gz_json(p))
        alt = alt.loc[alt["close"].notna()]
        if alt["date"].duplicated().any():       # 對照來源自己日期就錯位(例:期貨記在開盤那天晚上),比了也沒意義
            res[key] = {"error": f"對照來源同一天有兩筆({int(alt['date'].duplicated().sum())} 天),不比"}
            log(f"  [比對] {key}:{res[key]['error']}")
            continue
        a = mk.loc[mk["series"] == name, ["date", "open", "high", "low", "close"]]
        m = a.merge(alt, on="date", suffixes=("", "_alt"))
        if how == "returns":
            r = np.log(m["close"]).diff()
            r_alt = np.log(m["close_alt"]).diff()
            ok = r.notna() & r_alt.notna()
            res[key] = {"common_days": int(len(m)), "return_corr": round(float(np.corrcoef(r[ok], r_alt[ok])[0, 1]), 4),
                        "same_sign": round(float((np.sign(r[ok]) == np.sign(r_alt[ok])).mean()), 4)}
        else:
            fields = ["open", "high", "low", "close"] if how == "ohlc" else ["close"]
            diff = pd.concat([(m[f] - m[f"{f}_alt"]).abs() for f in fields], axis=1).max(axis=1)
            worst = m.assign(diff=diff).nlargest(3, "diff")
            res[key] = {"common_days": int(len(m)), "max_abs_diff": round(float(diff.max()), 4),
                        "days_over_tol": int((diff > tol).sum()), "tolerance": tol,
                        "only_in_primary": int(len(a) - len(m)),
                        "only_in_other": int(len(alt.loc[alt["date"].between(a["date"].min(), a["date"].max())]) - len(m)),
                        "worst": [{"date": str(d.date()), "diff": round(float(x), 4)}
                                  for d, x in zip(worst["date"], worst["diff"])]}
        log(f"  [比對] {key}:{json.dumps(res[key], ensure_ascii=False)}")
    if res:
        C.META.mkdir(parents=True, exist_ok=True)
        (C.META / "market_cross_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res
