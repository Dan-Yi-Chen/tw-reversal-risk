"""韓股(KOSPI + KOSDAQ)日 K —— 給「跟 SOTA 論文 Kang (2025) 在同一個市場比較」用。

    from krdata import load_kr_prices
    from twrisk.labels import KANG_KIM, make_labels

    px = load_kr_prices()                         # 欄位名跟台股的 load_prices(adjust=True) 一樣
    lab = make_labels(px, KANG_KIM, include_holdout=True)   # 論文的設定:每檔每天都標

資料怎麼來、怎麼匯入、有哪些坑:docs/KR_DATA.md。
"""
from __future__ import annotations

import pandas as pd

from . import config as C

__all__ = ["load_kr_prices", "load_kr_table"]


def load_kr_table(name: str) -> pd.DataFrame:
    """讀 data/kr/tidy/ 的一個表:prices、index、securities。"""
    p = C.TIDY / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"沒有 {p}。先 `krdata import-data 檔案.zip`(或自己 `krdata download` + `krdata build`)")
    return pd.read_parquet(p)


def load_kr_prices(start=None, end=None, *, codes=None, markets=None, drop_spac: bool = True,
                   listed_only: bool = False, split_segments: bool = True) -> pd.DataFrame:
    """讀韓股價格,欄位名跟台股 `load_prices(adjust=True)` 一樣,twrisk 的標籤和特徵可以直接用。

    adj_open / adj_high / adj_low / adj_close  Naver 的還原價(停牌日開高低是空值、收盤延用前一天)
    volume_shares    成交股數,🔴 **沒有還原**(股票分割那天會跳一階)
    turnover_twd     成交金額的**估計值** = adj_close × volume_shares,單位是**韓元**。
                     名稱沿用台股,只是為了讓 `technical_features` 可以直接吃;跨過股票分割的量能比較會失真
    halted           停牌日
    ohlc_fixed       build 修過開高低(四捨五入補齊,或錯值改成空值)
    market           KOSPI / KOSDAQ(現在或下市前的市場)
    status           listed(現在上市)/ delisted(已下市)

    drop_spac        預設 True = 去掉 SPAC(기업인수목적회사,合併前價格幾乎不動)
    listed_only      True = 只留現在還上市的(會有倖存者偏差,只拿來比對論文用)
    split_segments   預設 True = 價格接不起來的地方(沒還原到的減資、代號給了另一家公司)切開,
                     每一段當成一檔股票:code 變成「代號#段」(第 0 段就是原本的代號),標籤和特徵的視窗不會跨過切點。
                     False = 跟 Naver 原始資料一樣接在一起(照論文原樣重做時用)

    低價股:還原價是整數,股價 10 元時 ±9% 可能只是跳 1 元。要濾的話在**樣本**那一層濾(預測日收盤太低的樣本不要),
    🔴 不要在這張價格表刪列 —— 刪掉某幾天,標籤的 29 天、特徵的回看視窗就會跳天。
    """
    px = load_kr_table("prices")
    sec = load_kr_table("securities").set_index("code")
    if start is not None:
        px = px[px["date"] >= pd.Timestamp(start)]
    if end is not None:
        px = px[px["date"] <= pd.Timestamp(end)]
    if codes is not None:
        px = px[px["code"].isin({str(c).strip() for c in codes})]
    px = px.assign(market=px["code"].map(sec["market"]), status=px["code"].map(sec["status"]))
    if markets is not None:
        px = px[px["market"].isin(set(markets))]
    if drop_spac:
        px = px[~px["code"].map(sec["is_spac"]).fillna(False).astype(bool)]
    if listed_only:
        px = px[px["status"] == "listed"]
    if split_segments:
        px = px.assign(code=px["code"].where(px["segment"] == 0, px["code"] + "#" + px["segment"].astype(str)))
    px = px.rename(columns={"open": "adj_open", "high": "adj_high", "low": "adj_low", "close": "adj_close",
                            "volume": "volume_shares"})
    px["turnover_twd"] = px["adj_close"] * px["volume_shares"]
    cols = ["code", "date", "market", "status", "adj_open", "adj_high", "adj_low", "adj_close",
            "volume_shares", "turnover_twd", "halted", "ohlc_fixed"]
    return px[cols].reset_index(drop=True)
