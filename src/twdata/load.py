"""組員讀資料的入口 —— 平常只會用到這個檔。

    from twdata import load_prices, load_universe

    px = load_prices("2020-01-01", adjust=True)          # 還原價,已排除非普通股
    px = load_prices(codes=["2330", "2317"], adjust=False)

🔴 **一律從這裡讀,不要自己 `pd.read_parquet('data/tidy/...')`。**
   直接讀 parquet 拿到的是**未還原**的原始價,而且沒有套上市日與處置旗標。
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


def load_prices(start=None, end=None, *, codes=None, markets=None,
                adjust: bool = True, drop_disposed: bool = False,
                common_only: bool = True) -> pd.DataFrame:
    """讀價格。

    adjust=True     套除權息還原(見 corporate_actions);會多出 adj_* 欄,原始價保留不動
    drop_disposed   True = 丟掉處置公告期間的列。預設 False(**標記優於刪除**)
    common_only     只留普通股(含創新板),排除 ETF / 權證 / 存託憑證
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

    if common_only:
        u = load_table("universe")
        if u is not None and "is_common_stock" in u:
            keep = set(u.loc[u["is_common_stock"].fillna(True), "code"])
            px = px[px["code"].isin(keep)]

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
        px["disp_announced"] = px["disp_announced"].fillna(False).astype(bool)
        if drop_disposed:
            px = px[~px["disp_announced"]].reset_index(drop=True)
    else:
        px["disp_announced"] = False

    return px
