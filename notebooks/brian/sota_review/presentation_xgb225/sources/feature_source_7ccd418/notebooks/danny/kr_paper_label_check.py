"""韓股資料 × 論文的標籤:樣本數、三類比例跟論文 Table I 對不對得上(只數標籤,不訓練模型)。

    python -m krdata import-data krdata_tidy_….zip      # 先匯入韓股資料包
    python notebooks/danny/kr_paper_label_check.py

論文 Kang (2025), arXiv:2504.02249:2006-01-02 ~ 2024-12-31,KOSPI + KOSDAQ,每檔每天都標,
window 100 時 8,566,617 筆;時間到 36.16%、停利 34.89%、停損 28.95%。
論文沒寫有沒有包含已下市股票、SPAC、停牌日怎麼處理,所以這裡幾種都算,看哪一種最接近。
"""
from __future__ import annotations

import numpy as np

from krdata import load_kr_prices
from twrisk.labels import KANG_KIM, make_labels

PAPER = {"n": 8_566_617, "time_limit": 0.3616, "take_profit": 0.3489, "stop_loss": 0.2895}


def count(px, window=100, from_2006=True):
    lab = make_labels(px, KANG_KIM, include_holdout=True)      # 韓股沒有我們的測試期,標籤全部打開
    if from_2006:                                               # 論文的資料從 2006 年開始,window 只能從那裡往回數
        lab = lab[lab["date"] >= "2006-01-02"]
    lab = lab.assign(pos=lab.groupby("code").cumcount())
    m = lab["date"].between("2006-01-02", "2024-12-31") & lab["y"].notna() & (lab["pos"] >= window - 1)
    share = lab.loc[m, "outcome"].value_counts(normalize=True)
    return int(m.sum()), {k: float(share.get(k, 0)) for k in ("time_limit", "take_profit", "stop_loss")}


def main():
    print(f"論文:{PAPER['n']:,} 筆  " + "  ".join(f"{k} {PAPER[k]:.2%}" for k in ("time_limit", "take_profit", "stop_loss")))
    cases = [("全部(含已下市),去掉 SPAC", dict()),
             ("全部(含已下市),含 SPAC", dict(drop_spac=False)),
             ("只有現在上市的,去掉 SPAC", dict(listed_only=True)),
             ("只有現在上市的,含 SPAC", dict(listed_only=True, drop_spac=False))]
    for name, kw in cases:
        px = load_kr_prices(start="2000-01-01", end="2025-03-31", **kw)
        n, share = count(px)
        print(f"  {name:22s} {n:>10,} 筆({n / PAPER['n'] - 1:+.1%})  "
              + "  ".join(f"{k} {share[k]:.2%}({share[k] - PAPER[k]:+.2%})" for k in share))
    px = load_kr_prices(start="2000-01-01", end="2025-03-31")
    live = px[~px["halted"].astype(bool)]
    n, share = count(live)
    print(f"  {'同第一列,但停牌日整列拿掉':20s} {n:>10,} 筆({n / PAPER['n'] - 1:+.1%})  "
          + "  ".join(f"{k} {share[k]:.2%}({share[k] - PAPER[k]:+.2%})" for k in share))
    cheap = px.groupby("code")["adj_close"].transform("median") < 1000
    n, share = count(px[~cheap])
    print(f"  {'同第一列,去掉中位數股價 < 1,000 元的':18s} {n:>10,} 筆({n / PAPER['n'] - 1:+.1%})  "
          + "  ".join(f"{k} {share[k]:.2%}({share[k] - PAPER[k]:+.2%})" for k in share))
    print(f"\n(價格 {len(px):,} 列、{px['code'].nunique():,} 檔;停牌列 {int(px['halted'].sum()):,};"
          f"收盤 < 100 元的列 {np.mean(px['adj_close'] < 100):.2%})")


if __name__ == "__main__":
    main()
