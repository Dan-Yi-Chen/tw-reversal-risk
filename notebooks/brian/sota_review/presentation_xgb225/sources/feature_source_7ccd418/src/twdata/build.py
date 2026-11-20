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
| `listed` | boolean | 當天是否在交易所的收盤行情裡(= 當天上市櫃)。見 `_listing_status` |
| `exch_confirmed` | boolean | 交易所當天的行情有成交、收盤價相同。見 `_exchange_confirmed` |

🔴 為什麼是 long format 不是寬表:寬表(日期 × 代號)看起來好用,但欄名就是代號,
   公司改名或同代號重複出現時會安靜地變成兩欄半截資料,而且不會報錯。
   long format 的 `code` 是資料不是欄名,join 的時候錯不了。

🔴 為什麼不存還原價:還原因子會隨著「之後又發生新的除權息」而改變,
   存下來就會過期。所以只存原始價 + 事件表,讀取時 (`load.load_prices(adjust=True)`) 才套。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import corporate_actions, disposition, prices, schema, universe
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


def _cross_check(fm: pd.DataFrame, tw: pd.DataFrame, log=print) -> pd.DataFrame:
    """兩個來源在重疊的 (日期,代號) 上對不對得起來。

    這不是形式主義。雙來源交叉比對在本專案已經抓到過一個真 bug
    (ETF 被誤判成下市股),那個 bug 單看一個來源永遠發現不了。
    """
    m = fm.merge(tw, on=["date", "code"], suffixes=("_fm", "_tw"))
    if m.empty:
        log("  [交叉比對] 兩來源沒有重疊區間,略過")
        return m
    rows = []
    for c in ("open", "high", "low", "close", "volume_shares"):
        a, b = m[f"{c}_fm"].astype("float64"), m[f"{c}_tw"].astype("float64")
        both = a.notna() & b.notna()
        if not both.any():
            continue
        diff = (a[both] - b[both]).abs()
        rel = diff / b[both].abs().where(b[both].abs() > 0)
        rows.append({"欄位": c, "可比列數": int(both.sum()),
                     "完全相同": float((diff == 0).mean()),
                     "相對差 >0.1%": float((rel > 0.001).mean()),
                     "最大相對差": float(rel.max()) if len(rel) else 0.0})
    rep = pd.DataFrame(rows)
    log(f"  [交叉比對] FinMind vs 證交所直連,重疊 {len(m):,} 列")
    for r in rows:
        flag = "✅" if r["完全相同"] > 0.999 else ("⚠️ " if r["相對差 >0.1%"] < 0.01 else "🔴")
        log(f"    {flag} {r['欄位']:<14} 完全相同 {100*r['完全相同']:6.2f}% · "
            f"差異>0.1% {100*r['相對差 >0.1%']:5.2f}% · 最大相對差 {r['最大相對差']:.4g}")
    # 成交量的差異幾乎全在上櫃(櫃買端點只算整股、FinMind 含零股),分市場講清楚
    mk = m["market_tw"] if "market_tw" in m else m.get("market")
    by_market = {}
    if mk is not None:
        for market, g in m.groupby(mk):
            a, b = g["volume_shares_fm"].astype("float64"), g["volume_shares_tw"].astype("float64")
            both = a.notna() & b.notna()
            if both.any():
                by_market[str(market)] = {"rows": int(both.sum()), "same": float((a[both] == b[both]).mean())}
        if by_market:
            log("    成交量分市場:" + " · ".join(f"{k} 完全相同 {100 * v['same']:.2f}%({v['rows']:,} 列)"
                                            for k, v in sorted(by_market.items(), key=lambda kv: kv[0] != "TWSE")))
    _save_cross_check(len(m), rows, by_market)
    return rep


def _save_cross_check(overlap: int, rows: list, by_market: dict) -> None:
    """存一份給 `twdata doctor` 讀,它的「來源混用」訊息才會是這份資料的實際數字。"""
    import json
    meta = C.TIDY.parent / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    out = {"overlap": overlap,
           "fields": {r["欄位"]: {"same": r["完全相同"], "diff_gt_0.1pct": r["相對差 >0.1%"]} for r in rows},
           "volume_by_market": by_market}
    (meta / "cross_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def _listing_status(df: pd.DataFrame, tw: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """每一列 (日期,代號) 當天有沒有上市櫃,以及掛在哪個市場。

    🔴 判準是**交易所當天的收盤行情裡有沒有這一檔**(沒成交的佔位列也算,那代表掛牌但沒成交),
       **不是**名冊的「上市日」。名冊的上市日是「**目前這個掛牌**」開始的日子 ——
       上櫃轉上市、創新板轉一般板、換發新股之後,都會變成新的日期。

    2026-09-24 實測(2019-01 ~ 2026-09 面板),舊做法「早於名冊上市日就丟掉」兩個方向都錯:
      · **誤砍**:40 檔普通股被砍掉 35,464 列**真實的**上市櫃交易(17 檔上櫃轉上市,
        其餘是創新板轉板或換發新股)。40 檔逐一核對過分界那天的名稱:全部是同一家公司
        (名稱相同或只是更名)、交易連續,**沒有任何一檔是代號回收**。
      · **漏放**:5 檔的興櫃資料(3,395 列)漏進來 —— 名冊日期太早,或已下市根本沒有日期。
        開高低收互相矛盾的 1,302 列**全部**落在這 3,395 列裡。
    快照判準的驗證:在快照裡的 3,328,053 列,收盤價 **100%** 落在台股的合法跳動單位上;
    不在快照裡的列(興櫃時期)有 6.2% 不在跳動單位上 —— 那是議價交易的價格。

    回傳 (listed, market),都跟 df 同 index:
      listed  True  = 當天在快照裡
              False = 當天兩個市場的快照都有,但裡面沒有這一檔 → 不是上市櫃交易(興櫃時期)
              <NA>  = 當天缺某個市場的快照,**判斷不了**(doctor 會列出是哪幾天)
      market  當天掛牌的市場。轉板的股票轉板前是 TPEX、轉板後是 TWSE,逐日正確。
              不在快照裡的列沿用這檔**第一次**出現在快照時的市場(= 它後來掛牌的市場)。
    """
    pres = (tw.sort_values("volume_shares", ascending=False, na_position="last")
              .drop_duplicates(["date", "code"])       # 轉板當天可能兩個市場都有 → 取有成交的
              [["date", "code", "market"]]
              .rename(columns={"market": "_snap_mkt"}))
    days = {m: set(g) for m, g in tw.groupby("market")["date"]}
    judged_days = days.get("TWSE", set()) & days.get("TPEX", set())

    snap = df[["date", "code"]].merge(pres, on=["date", "code"], how="left")["_snap_mkt"].to_numpy()
    in_snap = pd.notna(snap)
    judged = df["date"].isin(judged_days).to_numpy()
    listed = pd.Series(pd.array(np.where(in_snap, True, np.where(judged, False, None)),
                                dtype="boolean"), index=df.index)

    first_mkt = pres.sort_values("date").drop_duplicates("code").set_index("code")["_snap_mkt"]
    market = (pd.Series(snap, index=df.index, dtype="object")
                .fillna(df["code"].map(first_mkt))
                .fillna(df["market"]))
    return listed, market


def _exchange_confirmed(df: pd.DataFrame, tw: pd.DataFrame) -> pd.Series:
    """每一列對照交易所當天自己的收盤行情:有成交而且收盤價相同 = True。

    用途:分辨「冷門股真的連幾天同價同量」和「來源拿前一天的值填空」—— 兩者在這一列本身
    長得一模一樣,只有交易所的紀錄分得出來(doctor 的「前值填充」靠它)。
      True  = 交易所當天有成交、收盤價相同
      False = 交易所有這一檔,但當天沒成交或收盤價不同
      <NA>  = 交易所當天沒有這一檔的行情(興櫃時期、缺快照),或這一列本身沒有價格
    """
    ex = (tw.sort_values("volume_shares", ascending=False, na_position="last")
            .drop_duplicates(["date", "code"])                # 轉板當天可能兩個市場都有 → 取有成交的
            [["date", "code", "close", "volume_shares"]]
            .rename(columns={"close": "_ex_close", "volume_shares": "_ex_vol"}))
    m = df[["date", "code", "close"]].merge(ex, on=["date", "code"], how="left")
    judged = (m["_ex_vol"].notna() & m["close"].notna()).to_numpy()
    same = ((m["_ex_vol"].fillna(0) > 0) & (m["_ex_close"] == m["close"])).to_numpy()
    return pd.Series(pd.array(np.where(judged, same, None), dtype="boolean"), index=df.index)


def build_prices(log=print) -> pd.DataFrame:
    from . import finmind_source

    tw = pd.concat([f for f in (_records_to_frame("TWSE"), _records_to_frame("TPEX")) if not f.empty],
                   ignore_index=True) if any(C.RAW_TWSE.rglob("*.json.gz")) or any(C.RAW_TPEX.rglob("*.json.gz")) \
        else pd.DataFrame(columns=["date", "code", "market", "open", "high", "low", "close",
                                   "volume_shares", "turnover_twd", "trades"])
    if not tw.empty:
        tw["source"] = "twse"
    fm = finmind_source.build_prices()

    if fm.empty and tw.empty:
        raise RuntimeError("raw 裡沒有任何價格資料,先跑 `twdata fetch-finmind` 或 `twdata fetch`")

    if not fm.empty and not tw.empty:
        _cross_check(fm, tw, log=log)
        # FinMind 是主要來源;證交所直連補它沒有的 (日期,代號)
        key_fm = set(zip(fm["date"], fm["code"]))
        fill = tw[[(d, c) not in key_fm for d, c in zip(tw["date"], tw["code"])]].copy()
        log(f"  [來源] FinMind {len(fm):,} 列(主) + 證交所直連補 {len(fill):,} 列")
        # 成交量口徑跟 FinMind 不同的市場(上櫃:只算一般交易整股),補進來的列只留價格、量能留空 ——
        # 不然同一欄混了兩種定義。價格兩邊 100% 相同,不受影響。
        other = ~fill["market"].map(C.EXCHANGE_VOLUME_MATCHES_FINMIND).eq(True)
        if other.any():
            fill.loc[other, ["volume_shares", "turnover_twd", "trades"]] = None
            log(f"  [來源] 其中 {int(other.sum()):,} 列來自櫃買直連,成交量口徑跟 FinMind 不同 → 量能欄留空、價格保留")
        df = pd.concat([fm, fill], ignore_index=True)
    else:
        df = fm if not fm.empty else tw
        log(f"  [來源] 只有 {'FinMind' if not fm.empty else '證交所直連'} · {len(df):,} 列")

    n0 = len(df)
    # 同一 (日期, 代號) 只能有一列。轉板的當天有可能兩市場都出現 —— 保留成交量大的那筆。
    df = (df.sort_values("volume_shares", ascending=False)
            .drop_duplicates(subset=["date", "code"], keep="first"))
    if len(df) < n0:
        log(f"  [去重] (日期,代號) 重複 {n0 - len(df):,} 列(多半是轉板當天),保留成交量大的")

    # 🔴 非正數的價格**不是價格**,一律轉成缺值。
    #    FinMind 在「當天只有零股成交、沒有整股成交價」的日子會回 OHLC = 0.0
    #    (實測 40 列,成交量 3~6,677 股,中位 174 股 = 不到一張)。
    #    留著 0 的話報酬率會算出 −100%,是會直接汙染整個研究的那種錯。
    #    ⚠️ 已確認這些 (日期,代號) 在證交所那邊也沒有價格 —— 不是 FinMind 漏抓,
    #       是那天真的沒有整股成交。所以**保留這一列與成交量**(零股交易是真的發生了),
    #       只把價格留空 —— NaN 會在報酬計算裡正確傳播,0 不會。
    px_cols = ["open", "high", "low", "close"]
    nonpos = (df[px_cols] <= 0).any(axis=1)
    if nonpos.any():
        log(f"  [清理] {int(nonpos.sum()):,} 列的價格 ≤0(只有零股成交的日子)→ 轉成缺值,成交量保留")
        df.loc[nonpos, px_cols] = df.loc[nonpos, px_cols].where(df.loc[nonpos, px_cols] > 0)

    # 完全沒有成交的列(成交量 0 且沒有價格)不是資料,是佔位 → 丟掉,**但不要補值**
    no_trade = (df["volume_shares"].fillna(0) == 0) & df["close"].isna()
    if no_trade.any():
        log(f"  [清理] 丟掉 {int(no_trade.sum()):,} 列無成交且無價格的佔位列")
        df = df[~no_trade]

    # 上市櫃狀態與市場別:以交易所逐日快照為準(FinMind 不分市場,也分不出興櫃)
    if not tw.empty:
        df["listed"], df["market"] = _listing_status(df, tw)
    else:
        df["listed"] = pd.array([pd.NA] * len(df), dtype="boolean")
    n_t, n_f = int(df["listed"].eq(True).sum()), int(df["listed"].eq(False).sum())
    n_na = int(df["listed"].isna().sum())
    log(f"  [上市櫃狀態] 以交易所逐日快照判定:上市櫃 {n_t:,} 列 · "
        f"不在當天行情裡(興櫃時期){n_f:,} 列 · 判斷不了(缺快照){n_na:,} 列")
    if n_na:
        log(f"  ⚠️ {df.loc[df['listed'].isna(), 'date'].nunique():,} 天缺交易所快照 —— "
            f"`twdata fetch` 補抓那幾天再 build;在那之前這些列會被保留(寧可多留也不要誤砍)")

    df["exch_confirmed"] = (_exchange_confirmed(df, tw) if not tw.empty
                            else pd.Series(pd.array([pd.NA] * len(df), dtype="boolean"), index=df.index))
    c = df["exch_confirmed"]
    log(f"  [交易所確認] 收盤價與交易所當天行情相同 {int(c.eq(True).sum()):,} 列 · "
        f"對不上 {int(c.eq(False).sum()):,} 列 · 沒有交易所行情可對 {int(c.isna().sum()):,} 列")

    for c in ("volume_shares", "turnover_twd", "trades"):
        df[c] = df[c].astype("Int64")
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    df = schema.validate(df, schema.PRICES)        # 規格不符就不要寫出去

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
    has_raw = any(C.RAW_TWSE.rglob("*.json.gz")) or any((C.RAW / "finmind_price").glob("*.json.gz"))
    if not has_raw and any(C.TIDY.glob("prices_*.parquet")):
        # 組員用 `twdata import-data` 匯入的是**已經整理好的** tidy/,沒有 raw/ ——
        # 這不是錯誤,是正常的分工:只有資料負責人需要 build。
        # 早期版本這裡會直接丟 RuntimeError,導致 run.ps1 對每個匯入資料的組員都顯示「整理失敗」。
        log("  [略過] 這台電腦沒有 raw/ 原始資料,但已經有整理好的 tidy/ ——")
        log("         看起來你是用 `twdata import-data` 匯入的,**不需要 build**,資料可以直接用。")
        log("         (只有負責抓資料的人需要 build)")
        return {"skipped": True}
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
            # 已下市的代號不在名冊裡,拿不到它的 CFICode,只能從代號號段推。
            # 台股 **ETF / ETN 一律以 `00` 開頭,普通股不會** —— 所以這個推斷是安全的。
            # 早期版本把這裡寫死 is_common_stock=True,結果被清算下市的 ETF(0054)
            # 混進普通股面板,而且因為它「不在名冊」所以任何名冊型的濾網都攔不到。
            u = pd.concat([u, pd.DataFrame({
                "code": gone, "is_listed_now": False,
                "is_common_stock": [not c.startswith("00") for c in gone],
            })], ignore_index=True)
            log(f"  [下市] {len(gone):,} 檔出現在價格裡但不在交易所名冊 —— 標 is_listed_now=False,歷史保留")
        else:
            log("  [下市] 這段期間沒有偵測到下市股(區間太短時本來就會是 0)")
        u = schema.validate(u, schema.UNIVERSE)
        u.to_parquet(C.TIDY / "universe.parquet", index=False)
        n_common = int(u["is_common_stock"].fillna(False).sum())
        n_tib = int(u.get("is_innovation_board", pd.Series(dtype=bool)).fillna(False).sum())
        log(f"  [寫出] universe.parquet · 全部 {len(u):,} 檔(普通股 {n_common:,} · 創新板 {n_tib:,})")
    except FileNotFoundError as e:
        log(f"  [略過] {e}")

    log("[build] 除權息…")
    ev = schema.validate(corporate_actions.build_events(), schema.CORP_ACTIONS)
    ev.to_parquet(C.TIDY / "corp_actions.parquet", index=False)
    log(f"  [寫出] corp_actions.parquet · {len(ev):,} 個事件")

    log("[build] 處置…")
    dp = schema.validate(disposition.build_flags(), schema.DISPOSITION)
    dp.to_parquet(C.TIDY / "disposition.parquet", index=False)
    log(f"  [寫出] disposition.parquet · {len(dp):,} 個(代號×日)")

    log("[build] 融資融券…")
    from . import finmind_source
    mg = schema.validate(finmind_source.build_margin(), schema.MARGIN)
    mg.to_parquet(C.TIDY / "margin.parquet", index=False)
    if len(mg):
        cov = mg["margin_util"].notna().mean() if "margin_util" in mg else 0.0
        log(f"  [寫出] margin.parquet · {len(mg):,} 個(代號×日) · 融資使用率可算 {100*cov:.1f}%")
    else:
        log("  [寫出] margin.parquet · 0 列(還沒抓,跑 `twdata margin`)")

    log("[build] 外部市場…")
    from . import market
    mk = market.build_market(log=log)
    if len(mk):
        mk = schema.validate(mk, schema.MARKET)
        mk.to_parquet(C.TIDY / "market.parquet", index=False)
        log(f"  [寫出] market.parquet · {mk['series'].nunique()} 個序列 · {len(mk):,} 列")
    else:
        log("  [略過] 還沒抓外部市場資料(跑 `twdata market`)")

    return {"prices": len(px), "corp_actions": len(ev), "disposition": len(dp), "margin": len(mg),
            "market": len(mk)}
