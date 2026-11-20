"""事件與標籤 —— 共用區。兩套標籤都從這裡產生,**不要在自己的 notebook 另外算一份**。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN, KANG_KIM

    px = load_prices(adjust=True)
    ev = find_events(px)                        # 急漲後第一根下跌的事件
    main = make_labels(px, MAIN, at=ev)         # 主標籤:±10%、20 天、收盤價、兩類
    sota = make_labels(px, KANG_KIM, at=ev)     # SOTA 標籤:±9%、29 天、盤中高低點、三類
    sota_all = make_labels(px, KANG_KIM)        # SOTA 原本的設定:每個交易日都標

回傳的表都以 (code, date) 為鍵,`date` 是**做預測的那一天**:事件是第一根下跌那天(t+1),
「每天都標」就是那一天本身。特徵也用同一個鍵,直接 merge。

## 事件(第 t 天是高點)

    P(t) = max P(t−5 … t)          第 t 天是 t−5 到 t 之間的最高收盤
    P(t) / P(t−5) − 1 ≥ 15%        5 個交易日內漲了至少 15%
    P(t+1) < P(t)                  隔天第一次收跌,跌多少都算

P 一律是除權息還原收盤價(`adj_close`)。參數只用 2019–2023 年決定,不要改。

## 兩套標籤

| | MAIN(本專題) | KANG_KIM(SOTA,Kang & Kim 2025) |
|---|---|---|
| 起點 | 預測當天的收盤價 | 同左 |
| 兩條線 | +10% / −10% | +9% / −9% |
| 看幾天 | 之後 20 個交易日 | 之後 29 個交易日 |
| 怎麼算碰線 | 收盤價 | 盤中最高價 / 最低價 |
| 先跌到下面那條 | y = 1 反轉 | y = 1 停損(stop_loss) |
| 先漲到上面那條 | y = 0 延續 | y = 0 停利(take_profit) |
| 都沒碰到 | 最後一天收盤 ≤ 起點記 1,否則記 0 | y = 2 時間到(time_limit) |
| 同一天兩條都碰到 | 收盤價不會發生 | 時間到(照論文) |

KANG_KIM 的參數照論文**一個都不改**,跟 SOTA 比的時候標籤才算相同。
論文沒寫起點是哪一天的價格,這裡用「被標記那一天的收盤價」。

## 時間點

- 預測時點是 t+1 收盤、**當天資料都公布之後**(t+1 的融資融券也能用)。
- 標籤只看預測日之後的價格。`label_end` 是標籤看的最後一天;
  切資料時用它清掉跨過切點的樣本,見 `twrisk.splits`。

## 🔴 測試期保護

**2024-01-01 以後的標籤預設遮掉**(`y`、`outcome`、`hit_day` 是空值),
因為那段是最後只測一次的考卷。要做最終評估時才寫 `include_holdout=True`。
`label_end` 不會遮,切資料需要它。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOLDOUT_START = pd.Timestamp("2024-01-01")
EVENT_WINDOW = 5          # 幾個交易日內
EVENT_RISE = 0.15         # 漲了至少多少
# 「漲 ≥ 15%」「碰到 ±10%」都包含剛好等於。台股漲跌停常常剛好 ±10.000%(620 → 558),
# 用還原價相除會有浮點誤差,同一個剛好 −10% 有時算碰到、有時不算,而且只要多一筆除息(還原因子變了)
# 就可能翻(2026-11-17 換十年資料包時 3563 2026-03-06 的標籤就這樣翻了)。比較時放 1e-9 的容許誤差。
TIE_TOL = 1e-9


@dataclass(frozen=True)
class LabelRule:
    name: str
    horizon: int          # 看預測日之後幾個交易日
    up: float             # 上面那條線,0.10 = +10%
    down: float           # 下面那條線,0.10 = −10%
    touch: str            # "close" = 收盤價碰線;"high_low" = 盤中最高 / 最低價碰線
    neither: str          # "sign" = 都沒碰到時看最後一天的漲跌(兩類);"time_limit" = 另成一類(三類)
    classes: tuple        # y 的值依序代表什麼
    source: str


MAIN = LabelRule("main", 20, 0.10, 0.10, "close", "sign",
                 ("continuation", "reversal"), "本專題題目定義 3.1 版")
KANG_KIM = LabelRule("kang_kim_2025", 29, 0.09, 0.09, "high_low", "time_limit",
                     ("take_profit", "stop_loss", "time_limit"),
                     "Kang & Kim (2025), arXiv:2504.02249(預印本)")


def _prepare(px: pd.DataFrame, need_high_low: bool = False) -> pd.DataFrame:
    need = ["code", "date", "adj_close"] + (["adj_high", "adj_low"] if need_high_low else [])
    missing = [c for c in need if c not in px.columns]
    if missing:
        raise KeyError(f"缺少欄位 {missing}。請用 `load_prices(adjust=True)` 的輸出,不要用未還原價")
    d = px.loc[px["adj_close"].notna(), need].sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["_pos"] = g.cumcount()                                   # 這一檔的第幾列
    d["_left"] = g["code"].transform("size") - 1 - d["_pos"]   # 這一檔後面還有幾列
    return d


def find_events(px: pd.DataFrame, rise: float = EVENT_RISE) -> pd.DataFrame:
    """急漲後第一根下跌的事件。每列一個事件,`date` 是做預測的那一天(t+1)。

    rise = 5 天內至少漲多少,預設 15%(主標籤)。改它只是做敏感度分析(docs/LABEL_SENSITIVITY.md),主標籤不改。
    """
    d = _prepare(px)
    c = d["adj_close"].to_numpy(float)
    pos, left = d["_pos"].to_numpy(), d["_left"].to_numpy()
    n = EVENT_WINDOW
    # copy=True:pandas 3 的 to_numpy() 拿到的是唯讀陣列,下一行要改它
    rmax = pd.Series(c).rolling(n + 1, min_periods=n + 1).max().to_numpy(copy=True)
    rmax[pos < n] = np.nan                       # 視窗不能跨到上一檔股票
    lag = np.full_like(c, np.nan)
    lag[n:] = c[:-n]
    lag[pos < n] = np.nan
    nxt = np.full_like(c, np.nan)
    nxt[:-1] = c[1:]
    nxt[left < 1] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.flatnonzero(np.isclose(c, rmax) & (c / lag - 1 >= rise - TIE_TOL) & (nxt < c))
    return pd.DataFrame({
        "code": d["code"].to_numpy()[t + 1],
        "date": d["date"].to_numpy()[t + 1],          # 預測日 t+1
        "peak_date": d["date"].to_numpy()[t],         # 高點 t
        "rise_5d": c[t] / lag[t] - 1,                 # 高點前 5 天的漲幅
        "first_drop": c[t + 1] / c[t] - 1,            # 第一根下跌的跌幅(負數)
    })


def make_labels(px: pd.DataFrame, rule: LabelRule = MAIN, *, at: pd.DataFrame | None = None,
                include_holdout: bool = False) -> pd.DataFrame:
    """依 `rule` 產生標籤。

    at=None          每一個交易日都標(SOTA 論文的設定)
    at=find_events() 只標事件,起點是第一根下跌那天(t+1)的收盤價
    include_holdout  False(預設)= 2024-01-01 以後的標籤遮掉;最終評估時才設 True

    回傳 code、date、y、outcome、hit_day(第幾天碰線,沒碰到是空值)、label_end。
    最後幾天還湊不滿 `rule.horizon` 天的樣本,y 是空值、label_end 是 NaT。
    """
    d = _prepare(px, need_high_low=(rule.touch == "high_low"))
    c = d["adj_close"].to_numpy(float)
    if at is None:
        idx = np.arange(len(d))
    else:
        key = d[["code", "date"]].reset_index().rename(columns={"index": "_row"})
        m = at[["code", "date"]].merge(key, on=["code", "date"], how="left")
        if m["_row"].isna().any():
            raise ValueError(f"`at` 裡有 {int(m['_row'].isna().sum())} 列在價格資料裡找不到 —— "
                             "事件和標籤要用同一份 load_prices() 的輸出")
        idx = m["_row"].to_numpy(int)

    H = rule.horizon
    ok = d["_left"].to_numpy()[idx] >= H
    base = c[idx]
    if rule.touch == "close":
        up_px = dn_px = c
    elif rule.touch == "high_low":
        up_px, dn_px = d["adj_high"].to_numpy(float), d["adj_low"].to_numpy(float)
    else:
        raise ValueError(f"touch 只能是 'close' 或 'high_low',不是 {rule.touch!r}")

    first_up = np.full(len(idx), 0)
    first_dn = np.full(len(idx), 0)
    for k in range(1, H + 1):
        j = np.minimum(idx + k, len(c) - 1)      # 湊不滿的樣本最後會被 ok 遮掉
        with np.errstate(invalid="ignore"):
            hit_up = up_px[j] / base >= 1 + rule.up - TIE_TOL     # 剛好 +10% 算碰到(見 TIE_TOL)
            hit_dn = dn_px[j] / base <= 1 - rule.down + TIE_TOL   # 剛好 −10% 算碰到
        first_up[(first_up == 0) & hit_up] = k
        first_dn[(first_dn == 0) & hit_dn] = k
    up_first = (first_up > 0) & ((first_dn == 0) | (first_up < first_dn))
    dn_first = (first_dn > 0) & ((first_up == 0) | (first_dn < first_up))
    end_ret = c[np.minimum(idx + H, len(c) - 1)] / base - 1

    if rule.neither == "sign":
        y = np.where(dn_first, 1, np.where(up_first, 0, (end_ret <= 0).astype(int)))
        outcome = np.where(dn_first, "fell_first", np.where(up_first, "rose_first",
                           np.where(end_ret <= 0, "neither_lower", "neither_higher")))
    elif rule.neither == "time_limit":
        # 都沒碰到,或同一天兩條都碰到 → 時間到(照論文)
        y = np.where(dn_first, 1, np.where(up_first, 0, 2))
        outcome = np.asarray(rule.classes, dtype=object)[y]
    else:
        raise ValueError(f"neither 只能是 'sign' 或 'time_limit',不是 {rule.neither!r}")
    hit = np.where(up_first, first_up, np.where(dn_first, first_dn, 0))

    out = pd.DataFrame({
        "code": d["code"].to_numpy()[idx],
        "date": d["date"].to_numpy()[idx],
        "y": pd.array(np.where(ok, y, -1), dtype="Int64"),
        "outcome": pd.array(np.where(ok, outcome, None), dtype="string"),
        "hit_day": pd.array(np.where(ok & (hit > 0), hit, -1), dtype="Int64"),
        "label_end": pd.to_datetime(np.where(ok, d["date"].to_numpy()[np.minimum(idx + H, len(c) - 1)],
                                             np.datetime64("NaT", "ns"))),
    })
    out.loc[out["y"] == -1, "y"] = pd.NA
    out.loc[out["hit_day"] == -1, "hit_day"] = pd.NA
    if not include_holdout:
        late = out["date"] >= HOLDOUT_START
        out.loc[late, ["y", "outcome", "hit_day"]] = pd.NA
    out.attrs.update(rule=rule.name, horizon=H, holdout_masked=not include_holdout)
    return out


def class_table(labels: pd.DataFrame) -> pd.DataFrame:
    """每年各類的比例(%),只算有標籤的列。遮掉的測試期不會出現。"""
    lab = labels.dropna(subset=["y"])
    t = pd.crosstab(lab["date"].dt.year, lab["outcome"], normalize="index").mul(100).round(1)
    t["n"] = lab.groupby(lab["date"].dt.year).size()
    return t
