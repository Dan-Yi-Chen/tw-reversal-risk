"""組員讀資料的入口 —— 平常只會用到這個檔。

    from twdata import load_prices, load_universe

    px = load_prices("2020-01-01", adjust=True)          # 還原價,已排除非普通股
    px = load_prices(codes=["2330", "2317"], adjust=False)

🔴 **一律從這裡讀,不要自己 `pd.read_parquet('data/tidy/...')`。**
   直接讀 parquet 拿到的是**未還原**的原始價,而且沒有濾掉興櫃時期、沒有套處置旗標。
   這不是潔癖 —— 之前有專案就是因為各處自己讀檔,結果同一份資料在不同腳本裡
   有不同的清洗程度,追了很久才發現兩張圖對不起來。
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from .corporate_actions import adjustment_table

_PRICE_COLS = ["date", "code", "market", "open", "high", "low", "close",
               "volume_shares", "turnover_twd", "trades"]


def load_table(name: str) -> pd.DataFrame | None:
    p = C.TIDY / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def load_universe(common_only: bool = True) -> pd.DataFrame:
    u = load_table("universe")
    if u is None:
        raise FileNotFoundError("還沒有 universe.parquet,先跑 `twdata universe` 再 `twdata build`")
    if common_only and "is_common_stock" in u:
        u = u[u["is_common_stock"].fillna(True)]
    return u.reset_index(drop=True)


def load_margin(start=None, end=None, *, codes=None) -> pd.DataFrame:
    """融資融券餘額。`margin_util`(融資餘額 ÷ 融資限額)已對股本正規化,比絕對餘額好用。"""
    m = load_table("margin")
    if m is None or m.empty:
        raise FileNotFoundError("還沒有融資融券資料,先跑 `twdata margin` 再 `twdata build`")
    if start is not None:
        m = m[m["date"] >= pd.Timestamp(start)]
    if end is not None:
        m = m[m["date"] <= pd.Timestamp(end)]
    if codes is not None:
        m = m[m["code"].isin({str(c).strip() for c in codes})]
    return m.reset_index(drop=True)


def load_prices(start=None, end=None, *, codes=None, markets=None,
                adjust: bool = True, drop_disposed: bool = False,
                common_only: bool = True, source: str | None = None,
                with_margin: bool = False, listed_only: bool = True) -> pd.DataFrame:
    """讀價格。

    adjust=True     套除權息還原(見 corporate_actions);會多出 adj_* 欄,原始價保留不動
    drop_disposed   True = 丟掉處置公告期間的列。預設 False(**標記優於刪除**)
    common_only     只留普通股(含創新板),排除 ETF / 權證 / 存託憑證
    source          None = 全部(FinMind 為主、證交所直連補洞);也可指定 "finmind" / "twse"
                    只想用單一來源做穩健性檢查時才需要指定
    with_margin     True = 併入融資融券(含 margin_util = 融資餘額/限額)
    listed_only     預設 True = 只留**當天有上市櫃**的列(`listed` 欄,由交易所逐日快照判定)。

        🔴 被丟掉的是**興櫃時期**的資料。FinMind 給的是一檔股票的完整歷史,
        包含它還在興櫃的那段;而興櫃是**議價交易**不是集合競價 ——
        開盤價不受當日最高/最低價約束、也不遵守跳動單位。
        本專案的範圍是**上市 / 上櫃 / 創新板**,不含興櫃,所以預設丟掉。
        要研究興櫃就設 False,但**不要拿興櫃的價格去算一般的報酬或波動特徵** ——
        它的價格形成機制不一樣。

        ⚠️ 判準是「交易所當天的收盤行情裡有沒有這一檔」,**不是名冊的上市日**。
        名冊的上市日在上櫃轉上市、換發新股後會變 —— 舊版照它切,誤砍了 40 檔
        共 35,464 列的真實交易,又漏放了 5 檔的興櫃資料。細節見 docs/DATA_HAZARDS.md 第 13 條。
        `listed` 是 <NA>(那天缺交易所快照、判斷不了)的列會保留,doctor 會列出是哪幾天。
    """
    files = sorted(C.TIDY.glob("prices_*.parquet"))
    if not files:
        raise FileNotFoundError("還沒有價格資料,先跑 `twdata fetch` 再 `twdata build`")
    if start is not None or end is not None:
        s_year = pd.Timestamp(start).year if start else 0
        e_year = pd.Timestamp(end).year if end else 9999
        files = [f for f in files if s_year <= int(f.stem.split("_")[1]) <= e_year]
    px = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    if start is not None:
        px = px[px["date"] >= pd.Timestamp(start)]
    if end is not None:
        px = px[px["date"] <= pd.Timestamp(end)]
    if codes is not None:
        px = px[px["code"].isin({str(c).strip() for c in codes})]
    if markets is not None:
        px = px[px["market"].isin(set(markets))]
    if source is not None:
        if "source" not in px.columns:
            raise KeyError("這份資料沒有 source 欄(build 版本太舊),重跑 `twdata build`")
        avail = sorted(px["source"].dropna().unique())
        px = px[px["source"] == source]
        if px.empty:
            raise ValueError(f"來源 {source!r} 在這個範圍內沒有資料;這份資料裡有的來源是 {avail}")

    if common_only:
        u = load_table("universe")
        if u is not None and "is_common_stock" in u:
            keep = set(u.loc[u["is_common_stock"].fillna(True), "code"])
            px = px[px["code"].isin(keep)]

    if listed_only:
        if "listed" not in px.columns:
            raise KeyError(
                "這份資料沒有 listed 欄(build 版本太舊),判斷不了哪些列是上市櫃交易。"
                "負責資料的人重跑 `twdata build`;其他人請匯入新的資料包(`twdata import-data`)。")
        # <NA> = 那天缺交易所快照、判斷不了 → 保留(寧可多留也不要誤砍;doctor 會列出是哪幾天)
        px = px[px["listed"].fillna(True).astype(bool)]

    px = px.sort_values(["code", "date"]).reset_index(drop=True)

    if adjust:
        ev = load_table("corp_actions")
        if ev is None or ev.empty:
            raise FileNotFoundError(
                "要求 adjust=True 但沒有除權息資料。先跑 `twdata corp-actions`,"
                "或明確寫 adjust=False 表示你知道拿到的是未還原價。")
        adj = adjustment_table(ev, codes=px["code"].unique())
        adj = adj.sort_values("ex_date")
        px = pd.merge_asof(
            px.sort_values("date"), adj,
            left_on="date", right_on="ex_date", by="code",
            direction="forward",          # 找「這一天之後」的下一個除權息
            allow_exact_matches=False,    # 除權息當天的價格已經是還原後的,不能再乘
        )
        f = px.pop("cum_factor").fillna(1.0)
        px = px.drop(columns=["ex_date"], errors="ignore")
        for c in ("open", "high", "low", "close"):
            px[f"adj_{c}"] = px[c] * f
        px["adj_factor"] = f
        px = px.sort_values(["code", "date"]).reset_index(drop=True)

    dp = load_table("disposition")
    if dp is not None and not dp.empty:
        flag = dp[["code", "date", "disp_announced"]]
        px = px.merge(flag, on=["code", "date"], how="left")
        # `.fillna(False)` 在 object 欄上是 pandas 3.0 的棄用路徑;`.eq(True)` 直接產生
        # 純 bool 欄,NaN 自然變 False,沒有 downcasting 警告。
        px["disp_announced"] = px["disp_announced"].eq(True)
        if drop_disposed:
            px = px[~px["disp_announced"]].reset_index(drop=True)
    else:
        px["disp_announced"] = False

    if with_margin:
        m = load_table("margin")
        if m is None or m.empty:
            raise FileNotFoundError(
                "要求 with_margin=True 但沒有融資融券資料,先跑 `twdata margin` 再 `twdata build`")
        px = px.merge(m, on=["code", "date"], how="left")
        # ⚠️ 融資融券是**當日盤後**公布的。拿它當隔日的特徵沒問題,
        #    但不要拿同一天的融資去解釋同一天的報酬 —— 那是前視。
        px = px.sort_values(["code", "date"]).reset_index(drop=True)

    return px
