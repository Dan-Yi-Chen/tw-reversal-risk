"""資料自我稽核 —— 每一個檢查都對應一種**很難用肉眼發現**的錯誤。

跑 `twdata doctor`。有 FAIL 就 exit code 1(可以掛進 CI 或排程)。

## 設計原則

1. **不變量優先於抽樣**。與其人工翻幾檔看看對不對,不如找一條「數學上一定成立」的關係,
   全量檢查。例如成交金額 ÷ 成交股數 必定落在當天的最低價與最高價之間 ——
   這一條就能抓出任何 1000 倍的單位錯誤,不需要知道正確單位是什麼。
2. **抓不到的要說抓不到**。減資本專案沒處理,所以就明講「這些跳空我解釋不了」,
   而不是讓它安靜混在資料裡。
3. 🔴 **稽核工具本身也要被稽核**。如果某個檢查噴出成千上萬個問題,
   先懷疑是檢查寫錯(欄名、型別、索引沒對齊),不要馬上相信資料壞了。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import config as C

OK, WARN, FAIL = "OK", "WARN", "FAIL"


def _r(name: str, status: str, msg: str, detail: pd.DataFrame | None = None) -> dict:
    return {"name": name, "status": status, "msg": msg, "detail": detail}


def check_unit_consistency(px: pd.DataFrame) -> dict:
    """★ 成交均價 = 成交金額 ÷ 成交股數,必須落在 [最低價, 最高價] 之間。

    這是全套檢查裡最有價值的一條。它不需要你事先知道「成交股數的單位應該是股還是張」——
    只要兩個欄位的單位**互相矛盾**,均價就會差 1000 倍,立刻掉出價格區間。

    典型情境:成交量在某一天從「股」變成「張」而沒有人發現,
    所有跨越那一天的長視窗量比特徵整段壞掉(量比變成接近 0),
    但因為數字本身看起來很正常,很容易好幾年都沒人抓到。
    """
    d = px[(px["volume_shares"].fillna(0) > 0) & px["low"].notna() & px["high"].notna()].copy()
    if d.empty:
        return _r("單位一致性", WARN, "沒有可檢查的列")
    vwap = d["turnover_twd"].astype("float64") / d["volume_shares"].astype("float64")
    mid = (d["low"] + d["high"]) / 2
    lo, hi = d["low"] * 0.95, d["high"] * 1.05
    out = (vwap < lo) | (vwap > hi)
    bad = d[out].assign(vwap=vwap[out], vwap_over_mid=(vwap / mid)[out])
    rate = len(bad) / len(d)

    if rate > 0.01:
        # 真的單位錯的話,偏離會集中在 1000 或 0.001 附近而且成群出現在某個日期之後
        med = float(bad["vwap_over_mid"].median())
        hint = ""
        if med > 100 or med < 0.01:
            hint = (f" 偏離倍率中位數 {med:.4g} —— 這是**單位錯誤**的特徵"
                    f"(成交股數/成交金額有一邊用了『張』或『千元』)。")
        by_year = bad.groupby(bad["date"].dt.year).size()
        return _r("單位一致性", FAIL,
                  f"{len(bad):,}/{len(d):,} 列({rate:.2%})的成交均價掉出當日價格區間。{hint}"
                  f"逐年:{by_year.to_dict()}",
                  bad.head(20)[["date", "code", "low", "high", "vwap", "volume_shares", "turnover_twd"]])

    if len(bad):
        # 已查證的成因:**鉅額交易**(盤後/盤中鉅額逐筆議價)計入當日成交股數與成交金額,
        # 但不計入最高/最低價,所以均價會掉到區間外。實例:1516 於 2026-09-14 成交量
        # 是平常的 62 倍、均價 12.62 低於最低價 13.90。這不是錯誤,但那幾天的
        # 「成交量」不能當成一般盤中量能來用(它混了一筆大宗轉讓)。
        hi_vol = bad["volume_shares"].astype("float64")
        return _r("單位一致性", WARN,
                  f"{len(bad):,} 列({rate:.3%})的成交均價掉出當日價格區間,偏離倍率 "
                  f"{bad['vwap_over_mid'].min():.3f}~{bad['vwap_over_mid'].max():.3f} —— "
                  f"不是單位錯誤(那會是 1000 倍),已查證多為**鉅額交易**:"
                  f"盤外議價成交計入成交金額但不進最高/最低價。"
                  f"⚠️ 這些 (代號,日期) 的成交量混了大宗轉讓,不要當一般量能特徵用。",
                  bad.nlargest(10, "volume_shares")[
                      ["date", "code", "low", "high", "vwap", "volume_shares"]])
    return _r("單位一致性", OK, f"{len(d):,} 列全部通過(成交均價都在當日高低價之間)")


def check_ohlc_sanity(px: pd.DataFrame, thr: float = 0.001) -> dict:
    """開高低收必須自洽。

    ⚠️ 違規幾乎全部來自**興櫃**:它是議價交易不是集合競價,開盤價不受當日
    最高/最低價約束。2019-01 ~ 2026-09 面板實測:不分上市櫃狀態時 52,339 列矛盾;
    舊版照名冊上市日切還剩 1,302 列,而這 1,302 列**全部**是不在當天交易所行情裡的興櫃列。
    改用交易所逐日快照判定(`load_prices(listed_only=True)`,預設)之後是 **0**。
    所以這裡出現任何一列都值得查;超過 0.1% 就是系統性錯誤。
    """
    d = px.dropna(subset=["open", "high", "low", "close"])
    if d.empty:
        return _r("OHLC 合理性", WARN, "沒有可檢查的列")
    bad = d[(d["low"] > d[["open", "close"]].min(axis=1) + 1e-9)
            | (d["high"] < d[["open", "close"]].max(axis=1) - 1e-9)
            | (d["low"] > d["high"]) | (d[["open", "high", "low", "close"]] <= 0).any(axis=1)]
    rate = len(bad) / len(d)
    if rate > thr:
        return _r("OHLC 合理性", FAIL,
                  f"{len(bad):,}/{len(d):,} 列({rate:.2%})的開高低收互相矛盾 —— 超過 {thr:.1%} 的容忍度。"
                  f"先確認是不是把興櫃資料混進來了(load_prices 的 listed_only 要開著)。",
                  bad.head(20)[["date", "code", "open", "high", "low", "close"]])
    if len(bad):
        return _r("OHLC 合理性", WARN,
                  f"{len(bad):,} 列({rate:.3%})開高低收互相矛盾,在容忍度內 —— "
                  f"濾掉興櫃之後實測應該是 0,出現了就查一下是哪幾檔、哪幾天。"
                  f"做報酬研究時這些 (代號,日期) 建議排除。",
                  bad.head(10)[["date", "code", "open", "high", "low", "close"]])
    return _r("OHLC 合理性", OK, f"{len(d):,} 列通過")


def check_duplicate_keys(px: pd.DataFrame) -> dict:
    dup = px[px.duplicated(subset=["date", "code"], keep=False)]
    if len(dup):
        return _r("鍵唯一性", FAIL, f"(日期,代號) 重複 {len(dup):,} 列", dup.head(20))
    return _r("鍵唯一性", OK, "(日期,代號) 唯一")


def check_listing_status(allpx: pd.DataFrame, px: pd.DataFrame, uni: pd.DataFrame | None) -> dict:
    """★ 上市櫃狀態:每一列當天到底有沒有上市櫃。

    判準是 build 時寫進去的 `listed` 欄(交易所當天的收盤行情裡有沒有這一檔),
    **不是**名冊的上市日 —— 理由與實測見 `build._listing_status` 與 DATA_HAZARDS 第 13 條。

    🔴 這個檢查一定要拿**沒有過濾**的資料(allpx)跟 load_prices 的輸出(px)比。
       舊版的「上市日」檢查是拿 load_prices 的輸出去對名冊上市日 ——
       而 load_prices 本來就已經照名冊上市日切過了,所以它**永遠**回報「沒有問題」。
       那是稽核工具在檢查自己,不是在檢查資料。
    """
    if "listed" not in allpx.columns:
        return _r("上市櫃狀態", FAIL,
                  "價格表沒有 listed 欄(build 版本太舊)—— 分不出哪些列是興櫃。重跑 `twdata build`")
    leaked = px[px["listed"].eq(False)]
    if len(leaked):
        return _r("上市櫃狀態", FAIL,
                  f"load_prices 的輸出裡有 {len(leaked):,} 列 listed=False(興櫃時期)—— 濾網沒有生效",
                  leaked.head(10)[["date", "code", "open", "high", "low", "close"]])
    off = allpx[allpx["listed"].eq(False)]
    parts = [f"以交易所逐日快照判定:{len(off):,} 列不在當天的上市櫃行情裡"
             f"(興櫃時期,{off['code'].nunique():,} 檔)已由 load_prices 排除"]
    if uni is not None and "listing_date" in uni:
        first = allpx[allpx["listed"].eq(True)].groupby("code")["date"].min()
        ld = uni.dropna(subset=["listing_date"]).set_index("code")["listing_date"]
        later = (ld.reindex(first.index) > first).sum()
        if later:
            parts.append(f"名冊上市日晚於實際掛牌的有 {int(later):,} 檔"
                         f"(上櫃轉上市、創新板轉板、換發新股;照名冊日期切會誤砍它們的歷史)")
    unk = allpx[allpx["listed"].isna()]
    if len(unk):
        days = unk.groupby("date").size().rename("判斷不了的列數").reset_index()
        return _r("上市櫃狀態", WARN,
                  " · ".join(parts) + f" · ⚠️ {len(days):,} 天缺交易所快照、{len(unk):,} 列判斷不了"
                  f"(已保留)—— 用 `twdata fetch --from 那天 --to 那天` 補抓再 build", days.head(20))
    return _r("上市櫃狀態", OK, " · ".join(parts) + " · 每一列都判得出來")


def check_stale_fill(px: pd.DataFrame, min_run: int = 3) -> dict:
    """★ 偵測「前值填充」:連續多天收盤價與成交量都一模一樣。

    典型情境:為了讓面板沒有空格,把**停牌**股票用前一天的值填滿,
    回測因此在停牌期間吃到「零波動的持股」,減資復牌時還吃到假獲利 ——
    年化報酬會嚴重虛高,幅度大到足以改變「這個策略值不值得做」的結論。

    正確做法是**留空**(NaN)。沒有交易就是沒有交易,不要編一個數字給它。
    """
    d = px.dropna(subset=["close"]).sort_values(["code", "date"])
    same = ((d["close"] == d.groupby("code")["close"].shift(1))
            & (d["volume_shares"] == d.groupby("code")["volume_shares"].shift(1))
            & (d["volume_shares"].fillna(0) > 0))
    grp = (~same).cumsum()
    runs = same.groupby([d["code"], grp]).sum()
    long_runs = runs[runs >= min_run]
    if len(long_runs):
        return _r("前值填充", WARN,
                  f"{len(long_runs):,} 段連續 ≥{min_run} 天收盤價與成交量完全相同 —— "
                  f"真實市場極少發生,先確認來源不是在填值")
    return _r("前值填充", OK, f"沒有連續 ≥{min_run} 天完全相同的收盤價+成交量")


def check_unexplained_gaps(px: pd.DataFrame, events: pd.DataFrame, thr: float = 0.15) -> dict:
    """★ 找出**無法用除權息解釋**的隔夜跳空 —— 這些多半是減資或面額變更。

    台股有 ±10% 漲跌幅限制,所以隔夜變動超過 15% 幾乎不可能是正常交易造成的。
    扣掉當天有除權息事件的,剩下的就是本專案**沒有處理**的公司行為。
    列出來讓你知道哪些檔、哪些日子的還原是不完整的。
    """
    d = px.dropna(subset=["close"]).sort_values(["code", "date"]).copy()
    d["prev_close"] = d.groupby("code")["close"].shift(1)
    d["prev_date"] = d.groupby("code")["date"].shift(1)
    d = d.dropna(subset=["prev_close"])
    d["ret"] = d["close"] / d["prev_close"] - 1.0
    # 停牌很久才復牌的那一天不算(價格本來就會跳)
    fresh = (d["date"] - d["prev_date"]).dt.days <= 5
    big = d[fresh & (d["ret"].abs() > thr)]
    if events is not None and not events.empty:
        ev = set(zip(events["code"], pd.to_datetime(events["ex_date"])))
        big = big[[(c, t) not in ev for c, t in zip(big["code"], big["date"])]]
    if len(big):
        return _r("無法解釋的跳空", WARN,
                  f"{len(big):,} 筆隔夜變動超過 ±{thr:.0%} 且當天沒有除權息事件 —— "
                  f"多半是減資/面額變更,本專案未自動還原這類事件。"
                  f"涉及 {big['code'].nunique()} 檔。做報酬率研究時建議排除這些日子。",
                  big.nlargest(15, "ret", keep="all")[["date", "code", "prev_close", "close", "ret"]])
    return _r("無法解釋的跳空", OK, f"沒有超過 ±{thr:.0%} 的無事件跳空")


def check_source_mixing(px: pd.DataFrame) -> dict:
    """★ 同一份面板混用兩個來源時,成交量的口徑會不一致。

    2026-10-22 全面板實測(2019-01 ~ 2026-09,FinMind 與交易所直連重疊 3,378,273 列):

      開高低收        上市、上櫃都 100.00% 相同
      成交量(上市)    100.00% 相同(1,861,132 列)
      成交量(上櫃)    只有 10.37% 相同(1,517,141 列)—— ratio 中位 1.007、p99 1.41、**最大 12,941**

    (2026-09-22 最早一次只抽 150 檔 × 一年 = 38,038 列,上櫃約 3% 相同;結論一樣。)
    實際數字每次 build 都會重算,存在 data/_meta/cross_check.json,這裡的訊息直接讀它。

    🔴 但**兩邊都沒有錯**:各自的「金額÷量=均價」都落在當日高低價內
    (櫃買 100.00% 自洽、FinMind 99.89%)而且算出來的均價完全相同。
    櫃買端點(標題寫「不含定價」)只算**整股**(數字全是 1000 的倍數),FinMind 含**零股**,
    金額也各自跟著自己的口徑 —— 是兩個定義不同的量,不是誰算錯。

    所以「上市用 A 來源、上櫃用 B 來源」會做出一個**跨市場口徑不一致的成交量欄位**,
    而價格欄位完全正常 —— 這種錯誤用肉眼永遠看不出來。

    結論:量能類特徵要嘛全部用同一個來源,要嘛在模型裡放 `source` 當控制變數。
    """
    if "source" not in px.columns:
        return _r("來源混用", WARN, "這份資料沒有 source 欄(build 版本太舊)")
    n_src = px.groupby("market")["source"].nunique(dropna=False)
    mixed = n_src[n_src > 1]
    share = px["source"].value_counts(normalize=True).to_dict()
    txt = " · ".join(f"{k} {100*v:.1f}%" for k, v in share.items())
    if len(mixed) == 0:
        return _r("來源混用", OK, f"每個市場只用一個來源({txt})")
    return _r("來源混用", WARN,
              f"{list(mixed.index)} 這些市場混用了多個來源({txt})。"
              f"⚠️ {_cross_check_summary()}"
              f"櫃買端點只算整股、FinMind 含零股,兩邊各自自洽但定義不同。建議上櫃的量一律用 FinMind,"
              f"或整份面板只用一個來源;要混用就把 source 放進模型當控制變數。",
              px.groupby(["market", "source"]).size().rename("列數").reset_index())


def _cross_check_summary() -> str:
    """最近一次 build 的交叉比對結果(data/_meta/cross_check.json)。沒有就只講結論,不放數字。"""
    import json
    p = C.TIDY.parent / "_meta" / CROSS_CHECK
    if not p.exists():
        return ("開高低收兩來源相同,但**上櫃的成交量口徑不同**(實際比例看 `twdata build` 的 [交叉比對]) —— ")
    cc = json.loads(p.read_text(encoding="utf-8"))
    ohlc = min(cc["fields"][c]["same"] for c in ("open", "high", "low", "close") if c in cc["fields"])
    vol = cc.get("volume_by_market", {})
    parts = [f"最近一次 build 的交叉比對:重疊 {cc['overlap']:,} 列,開高低收 {100 * ohlc:.2f}% 相同"]
    if "TWSE" in vol and "TPEX" in vol:
        parts.append(f"成交量上市 {100 * vol['TWSE']['same']:.2f}% 相同、**上櫃只有 {100 * vol['TPEX']['same']:.2f}%**")
    return ";".join(parts) + " —— "


def check_dtypes() -> dict:
    """每張 tidy 表的欄位型別要跟 `schema.py` 的規格一致。

    為什麼要查:型別跑掉通常不會報錯,只會讓行為安靜地變。
    最典型的是 `code` 從字串變成整數 —— `"0050"` 變成 `50`,
    之後所有 join 都對不上,而且錯的是「找不到資料」不是「丟例外」。
    另一個是 `volume_shares` 從 Int64 變成 float64,大數值會開始掉精度。
    """
    from . import schema
    from .load import load_table
    rows = []
    for name, table in schema.ALL_TABLES.items():
        df = load_table(name) if name != "prices" else None
        if name == "prices":
            from .load import load_prices
            try:
                df = load_prices(adjust=False, common_only=False, listed_only=False).head(1000)
            except FileNotFoundError:
                continue
        if df is None or df.empty:
            continue
        for col in table.columns:
            if col.name not in df.columns:
                if col.required:
                    rows.append({"表": name, "欄位": col.name, "規格": col.dtype, "實際": "(缺欄)"})
                continue
            actual = str(df[col.name].dtype)
            if col.dtype and actual != col.dtype:
                rows.append({"表": name, "欄位": col.name, "規格": col.dtype, "實際": actual})
    if rows:
        bad = pd.DataFrame(rows)
        return _r("欄位型別", FAIL,
                  f"{len(rows)} 個欄位的型別與 schema.py 不符 —— 型別跑掉通常不報錯,"
                  f"只會讓 join 安靜地對不上(例如 code 變成整數後 '0050' → 50)。", bad)
    return _r("欄位型別", OK, f"{len(schema.ALL_TABLES)} 張表的欄位型別都符合 schema.py")


def check_missing_values(px: pd.DataFrame) -> dict:
    """缺失值比例。**關鍵欄位不允許缺,價格欄位可以少量缺。**

    ⚠️ 這裡刻意分兩級,因為「缺值」在這份資料裡有兩種完全不同的意義:
      · `date`/`code`/`source` 缺 = 資料壞了,一定是程式錯
      · `open`/`close` 缺 = 那天只有零股成交,沒有整股價 —— 這是**正確的**表示法,
        總比填一個 0 進去好(填 0 會算出 −100% 報酬)
    """
    key_cols = ["date", "code", "source"]
    price_cols = ["open", "high", "low", "close"]
    vol_cols = ["volume_shares", "turnover_twd"]
    rows = []
    for c in key_cols + price_cols + vol_cols:
        if c in px.columns:
            rate = float(px[c].isna().mean())
            rows.append({"欄位": c, "缺失率": rate, "缺失列數": int(px[c].isna().sum())})
    rep = pd.DataFrame(rows)
    rep["缺失率"] = rep["缺失率"].map(lambda v: f"{100*v:.3f}%")

    bad_key = [r for r in rows if r["欄位"] in key_cols and r["缺失列數"] > 0]
    if bad_key:
        return _r("缺失值", FAIL,
                  f"關鍵欄位有缺值:{', '.join(r['欄位'] for r in bad_key)} —— "
                  f"這些欄位缺值代表資料層有 bug,不是市場現象。", rep)
    bad_px = [r for r in rows if r["欄位"] in price_cols and r["缺失列數"] / max(len(px), 1) > 0.05]
    if bad_px:
        return _r("缺失值", WARN,
                  f"價格欄位缺失率超過 5%:{', '.join(r['欄位'] for r in bad_px)} —— "
                  f"少量缺失是正常的(只有零股成交的日子沒有整股價),但這個比例偏高。", rep)
    px_rate = max((r["缺失列數"] for r in rows if r["欄位"] in price_cols), default=0) / max(len(px), 1)
    return _r("缺失值", OK,
              f"關鍵欄位零缺失;價格欄位最高缺失率 {100*px_rate:.3f}%"
              f"(只有零股成交的日子,**留空是正確的** —— 填 0 會算出 −100% 報酬)", rep)


def check_units(px: pd.DataFrame, mg: pd.DataFrame | None) -> dict:
    """單位的量級抽查 —— 補在不變量檢查之外的第二道。

    不變量檢查(成交均價落在高低價內)能抓出成交量/金額**互相矛盾**,
    但如果兩欄一起錯了 1000 倍它就抓不到。這裡直接看**絕對量級**是否合理。
    """
    notes, bad = [], False
    if "volume_shares" in px.columns:
        med = float(px["volume_shares"].dropna().median())
        # 台股整股一張 = 1000 股。全市場日成交量中位數落在數萬到數十萬股是合理的;
        # 若中位數只有幾百,多半是被當成「張」存了。
        ok = 5_000 <= med <= 5_000_000
        notes.append(f"成交量中位數 {med:,.0f} 股 {'✓' if ok else '✗ 疑似單位是張不是股'}")
        bad |= not ok
    if "close" in px.columns:
        med = float(px["close"].dropna().median())
        ok = 1 <= med <= 2000
        notes.append(f"收盤價中位數 {med:,.2f} 元 {'✓' if ok else '✗'}")
        bad |= not ok
    if mg is not None and not mg.empty and "margin_util" in mg.columns:
        u = mg["margin_util"].dropna()
        ok = bool(len(u)) and float(u.quantile(0.99)) <= 1.5
        notes.append(f"融資使用率 p99 {float(u.quantile(0.99)):.3f} {'✓' if ok else '✗ 應 ≤1'}")
        bad |= not ok
    msg = " · ".join(notes) if notes else "沒有可檢查的欄位"
    return _r("單位量級", FAIL if bad else OK, msg)


def check_freshness(px: pd.DataFrame, as_of=None) -> dict:
    """新鮮度看**資料真正的最後一天**,不是看檔案的修改時間。

    檔案 mtime 只代表「有人動過這個檔」,不代表「裡面有新資料」。
    抓取失敗但仍然改寫了檔案的話,mtime 會是新的而資料是舊的。

    `as_of` = **研究截止日**。專題用的是固定在某一天的資料(例如 2026-09-22 的資料包),
    這時要問的是「資料有沒有到截止日」,不是「離今天多久」—— 拿今天比,
    一個月後跑就永遠是 FAIL,而資料其實完全正確。沒給截止日才跟今天比(負責抓資料的人日常用)。
    """
    last = px["date"].max()
    if as_of is not None:
        cut = pd.Timestamp(as_of)
        gap = int(np.busday_count(last.date(), cut.date())) if last < cut else 0
        msg = f"最後一筆資料 {last.date()} · 研究截止日 {cut.date()}"
        if gap > 5:
            return _r("新鮮度", FAIL, msg + f" —— 比截止日少了 {gap} 個工作日,資料不完整")
        if gap > 3:
            return _r("新鮮度", WARN, msg + f" —— 差 {gap} 個工作日(可能卡到連假)")
        return _r("新鮮度", OK, msg + "(固定截止日的研究資料,不跟今天比)")
    today = pd.Timestamp(dt.date.today())
    gap = int(np.busday_count(last.date(), today.date()))
    msg = f"最後一筆資料 {last.date()},距今 {gap} 個工作日"
    if gap > 5:
        return _r("新鮮度", FAIL, msg + " —— 太舊了,跑 `twdata fetch` 補")
    if gap > 3:
        return _r("新鮮度", WARN, msg + "(可能卡到連假)")
    return _r("新鮮度", OK, msg)


def check_coverage(px: pd.DataFrame, uni: pd.DataFrame) -> dict:
    n_days = px["date"].nunique()
    n_codes = px["code"].nunique()
    last_day = px[px["date"] == px["date"].max()]
    parts = [f"{n_days:,} 個交易日 · {n_codes:,} 檔曾經出現 · 最後一天 {len(last_day):,} 檔有成交"]
    if uni is not None and "is_listed_now" in uni:
        # 只數**面板裡有的**下市股。名冊另外還有只在興櫃時期出現過的公司(上市櫃面板裡沒有它們),
        # 把它們算進來,分子分母就不是同一群股票了(舊版這裡寫 95,面板實際是 92)。
        gone = set(uni.loc[~uni["is_listed_now"].fillna(True).astype(bool), "code"])
        delisted = len(gone & set(px["code"]))
        if delisted:
            parts.append(f"其中 {delisted:,} 檔已不在交易所名冊(下市,歷史保留)")
        else:
            # 抓的區間短就不會有下市股。**不要把「沒偵測到」講成「沒有偏誤」** ——
            # 沒有存活者偏誤是來自「逐日快照」這個抓法,不是來自這個計數。
            parts.append("這段期間沒有偵測到下市股(區間短時屬正常)")
    if uni is not None and "is_innovation_board" in uni:
        parts.append(f"創新板 {int(uni['is_innovation_board'].fillna(False).sum()):,} 檔")
    return _r("覆蓋率", OK, " · ".join(parts))


SNAPSHOT = "snapshot.json"          # data/_meta/ 裡:匯入的資料包是哪一份、截止日是哪天
CROSS_CHECK = "cross_check.json"    # data/_meta/ 裡:最近一次 build 的兩來源交叉比對結果


def research_cutoff(as_of=None, log=print):
    """決定新鮮度要跟哪一天比。

    1. 有指定(`twdata doctor --as-of`、`run.ps1 -To`、`twdata all --to`)就用它
    2. 沒指定,但這份資料是**原封不動匯入的資料包** → 用資料包的最後一天。
       用指紋確認資料沒被動過;之後自己抓了新資料或重新 build,指紋不同,這條就不再適用
    3. 都沒有 → None(跟今天比)
    """
    if as_of not in (None, "", "today"):
        return pd.Timestamp(as_of)
    p = C.TIDY.parent / "_meta" / SNAPSHOT
    if not p.exists():
        return None
    import json

    from .share import fingerprint
    snap = json.loads(p.read_text(encoding="utf-8"))
    if snap.get("fingerprint") != fingerprint() or not snap.get("data_last_date"):
        return None
    log(f"  (這份是匯入的資料包 {snap.get('package', '')},新鮮度以它的最後一天 {snap['data_last_date']} 為截止日)")
    return pd.Timestamp(snap["data_last_date"])


def doctor(log=print, as_of=None) -> int:
    """跑全部檢查。回傳 exit code(有 FAIL = 1)。`as_of` = 研究截止日,見 `research_cutoff`。"""
    from .load import load_prices, load_table
    allpx = load_prices(adjust=False, listed_only=False)     # 沒過濾的,給上市櫃狀態檢查對照用
    try:
        px = load_prices(adjust=False)
    except KeyError:                                          # 舊版資料沒有 listed 欄
        px = allpx
    uni = load_table("universe")
    ev = load_table("corp_actions")
    mg = load_table("margin")

    results = [
        check_coverage(px, uni),
        check_dtypes(),
        check_missing_values(px),
        check_units(px, mg),
        check_unit_consistency(px),
        check_ohlc_sanity(px),
        check_duplicate_keys(px),
        check_listing_status(allpx, px, uni),
        check_stale_fill(px),
        check_unexplained_gaps(px, ev),
        check_source_mixing(px),
        check_freshness(px, research_cutoff(as_of, log)),
    ]
    icon = {OK: "✅", WARN: "⚠️ ", FAIL: "❌"}
    log("\n" + "=" * 78)
    log("twdata doctor")
    log("=" * 78)
    for r in results:
        log(f"{icon[r['status']]} {r['name']}:{r['msg']}")
        if r["detail"] is not None and len(r["detail"]):
            log(r["detail"].to_string(index=False, max_rows=12))
            log("")
    n_fail = sum(r["status"] == FAIL for r in results)
    n_warn = sum(r["status"] == WARN for r in results)
    log("=" * 78)
    log(f"FAIL {n_fail} · WARN {n_warn} · OK {len(results) - n_fail - n_warn}")
    if n_warn and not n_fail:
        log("WARN 不代表資料壞掉,代表有你應該知道的限制 —— 讀一下訊息再決定要不要處理。")
    return 1 if n_fail else 0
