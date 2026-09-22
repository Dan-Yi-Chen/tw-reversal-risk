"""raw(不可變快照)→ tidy(可重建的 parquet)。

tidy 層隨時可以砍掉重跑,raw 層不行。所以任何清洗邏輯都寫在這裡,不要回頭改 raw。

## 輸出 schema(`tidy/prices_{year}.parquet`,long format)

| 欄 | 型別 | 說明 |
|---|---|---|
| `date` | datetime64 | 交易日 |
| `code` | str | **只有代號**,四位數字。名稱在 universe 表 |
| `market` | str | TWSE / TPEX |
| `open/high/low/close` | float64 | **未還原**的原始成交價(元) |
| `volume_shares` | Int64 | 成交量,單位**股**(不是張)。單位寫進欄名就不會被誤用 |
| `turnover_twd` | Int64 | 成交金額(元) |
| `trades` | Int64 | 成交筆數 |

🔴 為什麼是 long format 不是寬表:寬表(日期 × 代號)看起來好用,但欄名就是代號,
   公司改名或同代號重複出現時會安靜地變成兩欄半截資料 —— 這是真的發生過的事故。
   long format 的 `code` 是資料不是欄名,join 的時候錯不了。

🔴 為什麼不存還原價:還原因子會隨著「之後又發生新的除權息」而改變,
   存下來就會過期。所以只存原始價 + 事件表,讀取時 (`load.load_prices(adjust=True)`) 才套。
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from . import corporate_actions, disposition, prices, universe
from .parse import to_float, to_int


def _records_to_frame(market: str) -> pd.DataFrame:
    rows = []
    for blob in prices.iter_raw(market):
        d = pd.Timestamp(blob["date"])
        for r in blob["rows"]:
            rows.append((d, str(r["code"]).strip(), market,
                         to_float(r["open"]), to_float(r["high"]), to_float(r["low"]),
                         to_float(r["close"]), to_int(r["volume_shares"]),
                         to_int(r["turnover_twd"]), to_int(r["trades"])))
    return pd.DataFrame(rows, columns=["date", "code", "market", "open", "high", "low",
                                       "close", "volume_shares", "turnover_twd", "trades"])


def build_prices(log=print) -> pd.DataFrame:
    parts = [f for f in (_records_to_frame("TWSE"), _records_to_frame("TPEX")) if not f.empty]
    if not parts:
        raise RuntimeError("raw 裡沒有任何價格快照,先跑 `twdata fetch`")
    df = pd.concat(parts, ignore_index=True)

    n0 = len(df)
    # 同一 (日期, 代號) 只能有一列。轉板的當天有可能兩市場都出現 —— 保留成交量大的那筆。
    df = (df.sort_values("volume_shares", ascending=False)
            .drop_duplicates(subset=["date", "code"], keep="first"))
    if len(df) < n0:
        log(f"  [去重] (日期,代號) 重複 {n0 - len(df):,} 列(多半是轉板當天),保留成交量大的")

    # 完全沒有成交的列(成交量 0 且沒有價格)不是資料,是佔位 → 丟掉,**但不要補值**
    no_trade = (df["volume_shares"].fillna(0) == 0) & df["close"].isna()
    if no_trade.any():
        log(f"  [清理] 丟掉 {int(no_trade.sum()):,} 列無成交且無價格的佔位列")
        df = df[~no_trade]

    for c in ("volume_shares", "turnover_twd", "trades"):
        df[c] = df[c].astype("Int64")
    df = df.sort_values(["date", "code"]).reset_index(drop=True)

    C.TIDY.mkdir(parents=True, exist_ok=True)
    for year, g in df.groupby(df["date"].dt.year):
        out = C.TIDY / f"prices_{year}.parquet"
        tmp = out.with_suffix(".parquet.tmp")
        g.reset_index(drop=True).to_parquet(tmp, index=False)
        tmp.replace(out)
        log(f"  [寫出] {out.name} · {len(g):,} 列 · {g['code'].nunique():,} 檔")
    return df


def build_all(log=print) -> dict:
    C.ensure_dirs()
    log("[build] 價格…")
    px = build_prices(log=log)

    log("[build] 名冊…")
    try:
        # 🔴 名冊要存**全部證券**(ETF、存託憑證、受益證券都留),只用 is_common_stock 標記。
        #    早期版本這裡只存普通股,結果 0050 這類四位數代號的 ETF 進得了價格層、
        #    卻不在名冊裡,兩邊相減就被誤判成「已下市」—— doctor 還據此印出
        #    「這就是沒有存活者偏誤的證據」,是假的。判斷下市**必須對照完整名冊**。
        u = universe.build_universe(common_only=False)
        traded = set(px["code"].unique())
        u["is_listed_now"] = True
        gone = sorted(traded - set(u["code"]))
        if gone:
            u = pd.concat([u, pd.DataFrame({"code": gone, "is_listed_now": False,
                                            "is_common_stock": True})], ignore_index=True)
            log(f"  [下市] {len(gone):,} 檔出現在價格裡但不在交易所名冊 —— 標 is_listed_now=False,歷史保留")
        else:
            log("  [下市] 這段期間沒有偵測到下市股(區間太短時本來就會是 0)")
        u.to_parquet(C.TIDY / "universe.parquet", index=False)
        n_common = int(u["is_common_stock"].fillna(False).sum())
        n_tib = int(u.get("is_innovation_board", pd.Series(dtype=bool)).fillna(False).sum())
        log(f"  [寫出] universe.parquet · 全部 {len(u):,} 檔(普通股 {n_common:,} · 創新板 {n_tib:,})")
    except FileNotFoundError as e:
        log(f"  [略過] {e}")

    log("[build] 除權息…")
    ev = corporate_actions.build_events()
    ev.to_parquet(C.TIDY / "corp_actions.parquet", index=False)
    log(f"  [寫出] corp_actions.parquet · {len(ev):,} 個事件")

    log("[build] 處置…")
    dp = disposition.build_flags()
    dp.to_parquet(C.TIDY / "disposition.parquet", index=False)
    log(f"  [寫出] disposition.parquet · {len(dp):,} 個(代號×日)")

    return {"prices": len(px), "corp_actions": len(ev), "disposition": len(dp)}
