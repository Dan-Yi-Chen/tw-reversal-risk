"""上市/上櫃證券名冊(含**上市日**與**創新板**判別)。

來源:證交所 ISIN 對照表(公開、免費、無 key)
    上市 https://isin.twse.com.tw/isin/C_public.jsp?strMode=2
    上櫃 https://isin.twse.com.tw/isin/C_public.jsp?strMode=4

## 這份名冊解決什麼

* **上市日**:名冊的「上市日」是**目前這個掛牌**開始的日子 —— 上櫃轉上市、創新板轉板、
  換發新股之後都會變成新的日期。🔴 **不能拿它判斷某一天有沒有上市**
  (實測照它切會誤砍 40 檔的真實歷史);那個要看交易所當天的收盤行情,見 `prices.listed`。
* **創新板**:創新板股票掛在**上市**(TWSE)底下,不是上櫃。名冊用**分段標題列**區隔
  (「股票」「創新板」「臺灣存託憑證」…),所以要邊走邊記現在在哪一段。
* **什麼才算普通股**:🔴 用 **CFICode**(`ES...` = 股權/股票),不要用分段標題文字比對。
  標題文字交易所改版就會變,CFICode 是 ISO 10962 國際標準。

## 兩個編碼與結構的坑

⚠️ 這個頁面是 **cp950**(Big5)編碼,不是 UTF-8。用 UTF-8 解會直接炸或變亂碼。
⚠️ 「有價證券代號及名稱」是**一個欄位**,代號和名稱中間夾**全形空白**(\\u3000)。
   🔴 千萬不要拿「代號 名稱」整串當鍵 —— 公司改名時同一檔會變成兩個不同的鍵,
   接起來就是兩欄半截資料。**鍵一律只用代號。**

## 下市怎麼辦

這份名冊是**當下**的在市清單,查不到已下市的公司。所以本專案的做法是:
  1. 每次抓都存一份帶日期的快照(append-only)→ 時間久了自然長出歷史在市名冊
  2. 出現在價格資料、但不在最新名冊裡的代號 = 已下市(或轉板),由 `build` 標成 `is_listed_now=False`
  3. 🔴 **不要因為一檔股票已下市就把它的歷史刪掉** —— 那正是存活者偏誤的來源
"""
from __future__ import annotations

import datetime as dt
import gzip
import re

import pandas as pd

from . import config as C
from .net import FetchError, get_bytes, polite_sleep, write_atomic

ISIN_URL = "https://isin.twse.com.tw/isin/C_public.jsp?strMode={mode}"
MODES = {"TWSE": 2, "TPEX": 4}          # 5 = 興櫃,本專案不收

_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]*>")


def _cell(html: str) -> str:
    return _TAG_RE.sub("", html).replace("&nbsp;", " ").strip()


def fetch_roster(market: str, *, force: bool = False) -> int:
    """抓一份名冊快照存進 raw。同一天重抓會跳過(除非 force)。"""
    C.ensure_dirs()
    today = dt.date.today().isoformat()
    p = C.RAW_ISIN / f"{today}_{market.lower()}.html.gz"
    if p.exists() and not force:
        return -1
    raw = get_bytes(ISIN_URL.format(mode=MODES[market]))
    if b"<table" not in raw.lower() and b"<TABLE" not in raw:
        raise FetchError(f"{market} 名冊回傳的不像 HTML 表格(長度 {len(raw)})")
    write_atomic(p, gzip.compress(raw))
    polite_sleep()
    return len(raw)


def parse_roster(market: str, path=None) -> pd.DataFrame:
    """解析最新(或指定)的名冊快照 → DataFrame。"""
    if path is None:
        cands = sorted(C.RAW_ISIN.glob(f"*_{market.lower()}.html.gz"))
        if not cands:
            raise FileNotFoundError(f"沒有 {market} 的名冊快照,先跑 `twdata universe`")
        path = cands[-1]
    with gzip.open(path, "rb") as f:
        html = f.read().decode("cp950", errors="replace")     # 🔴 cp950 不是 utf-8

    rows, section = [], ""
    for tr in _TR_RE.findall(html):
        cells = [_cell(c) for c in _TD_RE.findall(tr)]
        if len(cells) == 1 and cells[0]:
            section = cells[0]                                # 分段標題(「股票」「創新板」…)
            continue
        if len(cells) < 7 or cells[0].startswith("有價證券"):
            continue
        code_name, isin, listed, mkt, industry, cfi = cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]
        parts = re.split(r"[　\s]+", code_name.strip(), maxsplit=1)
        if not parts or not parts[0]:
            continue
        rows.append({
            "code": parts[0].strip(),                         # 🔴 鍵只有代號
            "name": (parts[1].strip() if len(parts) > 1 else ""),
            "isin": isin, "listing_date": listed or None,
            "market": market, "market_label": mkt,
            "board": section, "industry": industry, "cfi_code": cfi,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise FetchError(f"{market} 名冊解析出 0 列 —— 頁面結構可能改了,先看一眼 {path}")
    return df


def build_universe(*, common_only: bool = True) -> pd.DataFrame:
    """兩個市場的名冊合成一張表。

    common_only=True 時只留 CFICode 以 `ES` 開頭的(股權/普通股),
    這會**保留創新板**、排除 ETF / 權證 / 存託憑證 / 受益證券。
    """
    parts = []
    for mkt in MODES:
        df = parse_roster(mkt)
        parts.append(df)
    u = pd.concat(parts, ignore_index=True)
    u["is_common_stock"] = u["cfi_code"].astype(str).str.upper().str.startswith("ES")
    u["is_innovation_board"] = u["board"].astype(str).str.contains("創新板")
    # 權證(CFICode RW*)有好幾萬檔,而且代號是 6 碼永遠不會跟 4 位數的股票代號相撞。
    # 留著只會讓名冊變成一份權證清單,對這個專案沒有用途 → 一律排除。
    # ⚠️ ETF / 存託憑證 / 受益證券**要留**:它們有四位數代號,判斷「是否已下市」時
    #    必須拿完整名冊來比,否則 0050 這種會被誤判成下市股(踩過)。
    u = u[~u["cfi_code"].astype(str).str.upper().str.startswith("RW")].copy()
    if common_only:
        u = u[u["is_common_stock"]].copy()
    u["listing_date"] = pd.to_datetime(u["listing_date"], errors="coerce")
    u = u.drop_duplicates(subset=["code"], keep="first").sort_values("code").reset_index(drop=True)
    return u
