"""FinMind 來源:日行情(主要來源)與融資融券。

FinMind 是開源的台灣金融資料 API(Python 套件),本身彙整自證交所與櫃買。
本專案把它當**主要價格來源**,證交所直連那條(`prices.py`)降為**備援與交叉驗證**。

## 🔴 免費方案的關鍵限制:只能逐檔查,不能按日期查全市場

    dl.taiwan_stock_daily(stock_id="", ...)   → Your level is free. Please update...

這件事對本專案影響很大。逐檔查就需要一份「要查哪些代號」的清單,
而**清單一旦來自「今天還在市的股票」,存活者偏誤就整個回來了** ——
漏掉的正好是跌到下市的那批,也就是研究下行風險時最不能漏的樣本。

所以這裡的代號清單**優先取自上市與上櫃的逐日快照**(`raw/twse_daily/` + `raw/tpex_daily/`,
那天有掛牌的都在裡面),那份清單天生含已下市公司。只有在完全沒有快照時才退而求其次用
`taiwan_stock_info`,而且會印警告。

✅ **FinMind 有保留已下市公司的歷史**(2026-09-24 驗證):2019-01 ~ 2026-09 面板裡
   92 檔已下市的普通股(2019~2026 每年都有),FinMind 的資料**全部**一路到它們在
   交易所行情裡的最後一天,一檔都沒缺。
   ⚠️ 但「沒有存活者偏誤」要**兩個條件同時成立**:代號清單含下市股(上一段)**而且**
   FinMind 保留它們的歷史(這一段)。清單改成只用今天的名冊,偏誤就回來了。

## 欄名對應

FinMind 用 `max`/`min` 不是 `high`/`low`,量的欄位叫 `Trading_Volume`。
單位已實測確認是**股**:台積電 2026-09-15 成交金額 ÷ 成交股數 = 2390.7,
落在當日 2380~2405 之間(這就是 quality.check_unit_consistency 在跑的那條不變量)。
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd

from . import config as C
from .net import load_gz_json, save_gz_json

RAW_FM_PRICE = C.RAW / "finmind_price"
RAW_FM_MARGIN = C.RAW / "finmind_margin"

SLEEP = 0.35          # FinMind 有每小時請求上限;逐檔抓兩千檔要慢慢來
_RATE_HINTS = ("402", "429", "level is free", "Too Many Requests", "upper limit", "requests")


class RateLimited(RuntimeError):
    """碰到 FinMind 的額度上限。**不要當成資料錯誤吞掉** —— 停下來,等一小時再續跑。"""


def _loader():
    from FinMind.data import DataLoader
    import os
    dl = DataLoader()
    token = os.environ.get("FINMIND_TOKEN")
    if token:
        try:
            dl.login_by_token(api_token=token)
        except Exception as e:                         # token 壞掉要講,不要安靜用匿名跑
            raise RuntimeError(f"FINMIND_TOKEN 登入失敗: {e}") from e
    return dl


def _is_rate_limit(e: Exception) -> bool:
    s = str(e)
    return any(h.lower() in s.lower() for h in _RATE_HINTS)


def _drop_non_common(codes: set[str], log=print) -> set[str]:
    """排除 ETF / 存託憑證 / 受益證券,只留普通股(含創新板)。

    🔴 **判斷規則有一個非對稱性,弄反會出大事:**

        在名冊裡 + 不是普通股(CFI 非 ES*)  → 排除(ETF、TDR、受益證券)
        在名冊裡 + 是普通股                → 保留
        **不在名冊裡                       → 保留**

    最後一條是關鍵。名冊是**當下**的在市清單,**已下市的公司不在裡面**。
    如果把「不在名冊」當成排除條件,就會把所有下市公司一起殺掉 ——
    那正是存活者偏誤,而且是這個專案最不能犯的錯(我們研究的是下行風險,
    下市公司就是下行風險實現的極端樣本)。

    所以「不確定」一律保留,寧可多抓幾檔也不要漏掉輸家。
    """
    # ① 號段規則:**不需要名冊,無條件先做**。
    #    台股 ETF / ETN 一律 `00` 開頭,普通股不會 —— 所以即使它已下市、名冊查不到,
    #    也能安全判定。少了這條,被清算下市的 ETF(如 0054)會因為「不在名冊」
    #    而被當成下市普通股保留下來。
    #    🔴 這一步必須在「載入名冊」之前:早期版本把它放在後面,結果名冊載不到時
    #    提早 return,00 規則根本沒執行 —— 本機有資料所以測試過了,
    #    CI(乾淨機器)才抓到。組員若先跑 fetch-finmind 再跑 universe 也會中。
    dropped = sorted(c for c in codes if c.startswith("00"))
    keep = {c for c in codes if not c.startswith("00")}

    # ② 名冊規則:需要名冊。載不到就只做 ①,並且明說。
    try:
        from . import universe
        roster = universe.build_universe(common_only=False)
    except (FileNotFoundError, OSError):
        log(f"  ⚠️  沒有名冊快照,只能用號段排除 ETF({len(dropped)} 檔);"
            f"存託憑證等非 00 開頭的非普通股這次排除不到 —— 先跑 `twdata universe` 再重跑。")
        return keep
    known = dict(zip(roster["code"].astype(str), roster["is_common_stock"].fillna(False)))
    for c in sorted(keep):
        if not known.get(c, True):      # 在名冊且不是普通股 → 排除;不在名冊 → 保留
            keep.discard(c)
            dropped.append(c)
    if dropped:
        log(f"  [排除] {len(dropped):,} 檔非普通股(例 {sorted(dropped)[:6]})")
    return keep


def code_list(log=print) -> list[str]:
    """要抓哪些代號 —— 優先用逐日快照(含已下市),退路是今天的名冊(有偏誤)。

    🔴 **兩個市場的快照都要掃**。早期版本只掃 `RAW_TWSE`,結果上櫃專屬的代號
    (約 800 檔)從來沒進過清單 —— FinMind 不會抓它們,面板裡那些股票只好退回
    證交所直連那一版,而那一版的成交量口徑不含零股(見 DATA_HAZARDS 第 11 條)。
    症狀是「上櫃股票的量能系統性偏低」,而價格完全正常,肉眼看不出來。
    """
    codes: set[str] = set()
    n_files = 0
    for base in (C.RAW_TWSE, C.RAW_TPEX):
        for p in base.rglob("*.json.gz"):
            n_files += 1
            for r in load_gz_json(p)["rows"]:
                codes.add(str(r["code"]).strip())
    if codes:
        n0 = len(codes)
        codes = _drop_non_common(codes, log=log)
        log(f"  [清單] 取自 {n_files:,} 份逐日快照(上市+上櫃)→ {n0:,} 檔 "
            f"→ 排除 ETF/存託憑證等 {n0 - len(codes):,} 檔 → **{len(codes):,} 檔**"
            f"(含當時在市、現已下市的普通股)")
        return sorted(codes)
    log("  ⚠️  沒有逐日快照,退用 FinMind taiwan_stock_info —— **那是今天的清單,有存活者偏誤**。"
        "建議先跑 `twdata fetch` 產生快照。")
    info = _loader().taiwan_stock_info()
    return sorted({str(c) for c in info["stock_id"] if str(c).isdigit() and len(str(c)) == 4})


def _fetch_per_code(kind: str, out_dir: Path, fn, codes, start, end, *, force, log) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"fetched": 0, "skipped": 0, "empty": 0, "rows": 0}
    for i, code in enumerate(codes, 1):
        p = out_dir / f"{code}.json.gz"
        if p.exists() and not force:
            blob = load_gz_json(p)
            # 已抓範圍有涵蓋這次要求就跳過;沒涵蓋就重抓(不要只補頭尾,容易漏中間)
            if blob.get("start", "9999") <= start.isoformat() and blob.get("end", "") >= end.isoformat():
                stats["skipped"] += 1
                continue
        try:
            d = fn(stock_id=code, start_date=start.isoformat(), end_date=end.isoformat())
        except Exception as e:
            if _is_rate_limit(e):
                raise RateLimited(
                    f"抓到第 {i}/{len(codes)} 檔({code})時碰到 FinMind 額度上限。\n"
                    f"  已抓到的都存好了,等額度恢復後**重跑同一個指令就會從這裡續**。\n"
                    f"  設定 FINMIND_TOKEN 環境變數(免費註冊)可以拉高額度。\n"
                    f"  原始訊息: {str(e)[:200]}") from e
            log(f"  [{code}] 失敗(略過): {type(e).__name__}: {str(e)[:90]}")
            continue
        rows = [] if d is None or len(d) == 0 else d.to_dict("records")
        save_gz_json(p, {"code": code, "kind": kind, "start": start.isoformat(),
                         "end": end.isoformat(), "n_rows": len(rows), "rows": rows})
        stats["fetched"] += 1
        stats["rows"] += len(rows)
        if not rows:
            stats["empty"] += 1
        time.sleep(SLEEP)
        if i % 200 == 0:
            log(f"  …{i}/{len(codes)} 檔 · 新抓 {stats['fetched']:,} · 跳過 {stats['skipped']:,} · 共 {stats['rows']:,} 列")
    return stats


def fetch_prices(start: dt.date, end: dt.date, *, force=False, codes=None, log=print) -> dict:
    dl = _loader()
    codes = codes or code_list(log=log)
    log(f"[FinMind] 日行情 {start} → {end} · {len(codes):,} 檔")
    return _fetch_per_code("price", RAW_FM_PRICE, dl.taiwan_stock_daily, codes, start, end,
                           force=force, log=log)


def fetch_margin(start: dt.date, end: dt.date, *, force=False, codes=None, log=print) -> dict:
    """融資融券餘額 —— 反轉風險的**候選假說之一**(尚未驗證)。

    假說:融資是槓桿,股價一跌就可能面臨追繳與斷頭,被迫賣出又壓低股價,
    所以上漲後融資偏高的股票**可能**比較容易急殺。

    ⚠️ 這只是一個講得通的機制,**還沒有被驗證能預測任何東西**。
    融資會跟著股價走(大漲時加槓桿、大跌時被斷頭),很可能只是在重複價格已經告訴你的事。
    要比較「有融資」與「沒融資」兩個版本的模型,**多出來的預測力才算融資的功勞**。
    """
    dl = _loader()
    codes = codes or code_list(log=log)
    log(f"[FinMind] 融資融券 {start} → {end} · {len(codes):,} 檔")
    return _fetch_per_code("margin", RAW_FM_MARGIN, dl.taiwan_stock_margin_purchase_short_sale,
                           codes, start, end, force=force, log=log)


# ────────────────────────── raw → tidy ──────────────────────────
_PRICE_MAP = {"date": "date", "stock_id": "code", "open": "open", "max": "high",
              "min": "low", "close": "close", "Trading_Volume": "volume_shares",
              "Trading_money": "turnover_twd", "Trading_turnover": "trades"}


def build_prices() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW_FM_PRICE.glob("*.json.gz")):
        rows.extend(load_gz_json(p)["rows"])
    if not rows:
        return pd.DataFrame(columns=list(_PRICE_MAP.values()) + ["market", "source"])
    df = pd.DataFrame(rows)
    missing = [k for k in _PRICE_MAP if k not in df.columns]
    if missing:
        raise KeyError(f"FinMind 價格欄位缺 {missing};實際有 {list(df.columns)}")
    df = df[list(_PRICE_MAP)].rename(columns=_PRICE_MAP)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.strip()
    for c in ("volume_shares", "turnover_twd", "trades"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["market"] = pd.NA            # FinMind 不分市場,build 時由名冊補
    df["source"] = "finmind"
    return df


_MARGIN_MAP = {
    "date": "date", "stock_id": "code",
    "MarginPurchaseTodayBalance": "margin_balance",        # 融資餘額(張)
    "MarginPurchaseLimit": "margin_limit",                 # 融資限額
    "MarginPurchaseBuy": "margin_buy", "MarginPurchaseSell": "margin_sell",
    "ShortSaleTodayBalance": "short_balance",              # 融券餘額
    "ShortSaleBuy": "short_buy", "ShortSaleSell": "short_sell",
}


def build_margin() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW_FM_MARGIN.glob("*.json.gz")):
        rows.extend(load_gz_json(p)["rows"])
    if not rows:
        return pd.DataFrame(columns=list(_MARGIN_MAP.values()))
    df = pd.DataFrame(rows)
    suspended = df["Note"].astype(str).str.contains("O", regex=False) if "Note" in df.columns else None
    have = {k: v for k, v in _MARGIN_MAP.items() if k in df.columns}
    df = df[list(have)].rename(columns=have)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.strip()
    for c in df.columns:
        if c not in ("date", "code"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # 停止融資(註記 Note 有 "O")那天,融資限額一律記 0 ——「不能融資」只有一種寫法。
    # 來源在 2017-08-11 換了表示法:之前停止融資的股票照樣給限額(2016-01 ~ 2017-08-10 共 56,261 列),
    # 之後才記 0。不統一的話,2017-08 以前不能融資的股票會被當成可以融資(m_eligible = 1、使用率接近 0)。
    # 2017-08-11 以後「註記有 O」跟「限額 = 0」逐列一致(346,505 列,只有 1 列例外);
    # 註記有 O 的列,有融資買進的只有 0.09%。2026-11-17 查,見 docs/DATA_HAZARDS.md 第 14 條。
    if suspended is not None and "margin_limit" in df.columns:
        df.loc[suspended.to_numpy(), "margin_limit"] = 0.0
    # 融資使用率 = 餘額 / 限額。這比絕對餘額好用:它已經對股本大小正規化過。
    if {"margin_balance", "margin_limit"} <= set(df.columns):
        lim = df["margin_limit"].where(df["margin_limit"] > 0)
        df["margin_util"] = df["margin_balance"] / lim
    return df.drop_duplicates(subset=["code", "date"], keep="last").reset_index(drop=True)
