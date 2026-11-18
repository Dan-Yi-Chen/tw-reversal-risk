"""外部資料的研究(只用開發期):大盤波動跟急漲後的反轉有沒有關係?是個股自己的,還是大盤帶動的?結果見 docs/MARKET_CHECK.md。

    python notebooks/danny/market_check.py             # 正式(約 2 分鐘)
    python notebooks/danny/market_check.py --placebo   # 只測程式:大盤波動整天打亂(結果沒有意義)

1. 大盤波動三等分(描述):加權指數近 20 天波動高 / 中 / 低時,事件之後的反轉比例。
   - 2019–2023:探索時用的年份;2016–2018:2026-11-18 先寫好判準才跑的確認(探索時還沒有這三年的資料)
   - VIX 只附報。
2. 扣掉大盤的標籤:把主標籤的規則套在「股價 ÷ 指數」上(上市用加權指數、上櫃用櫃買指數,β = 1),
   看「大盤波動高 → 反轉少」還在不在。文獻的解釋(Nagel 2012;Daniel & Moskowitz 2016):高波動之後常接著大盤反彈,
   急漲股被一起拉上去。扣掉大盤之後效果消失,就是大盤帶動的;還在,就是個股本身也比較少反轉。
   附報:指數是價格指數、沒有股利(還原股價有),所以另外用「同一市場所有股票還原價的等權報酬指數」再扣一次。

外部序列一律用 usable_from 對齊(twrisk.features.market),標籤看的是事件之後的價格(本來就是答案,不是特徵)。
區間:每 20 個交易日一塊重抽 1000 次(種子 0)。🔴 只用開發期 2016–2023,測試期這支不會跑。
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from twdata import load_market, load_prices
from twrisk.features.market import asof_series
from twrisk.labels import MAIN, TIE_TOL, _prepare, find_events, make_labels

if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,特殊符號換成 ?,不會跑完才當掉
    sys.stdout.reconfigure(errors="replace", line_buffering=True)
ap = argparse.ArgumentParser(description="外部資料的研究(只用開發期)")
ap.add_argument("--placebo", action="store_true", help="只測程式:大盤波動整天打亂")
ARGS = ap.parse_args()
N_BOOT, BLOCK, H = 1000, 20, MAIN.horizon
HOLDOUT = pd.Timestamp("2024-01-01")
pd.set_option("display.width", 200)

# ---------------------------------------------------------------- 事件、標籤、外部序列
px = load_prices(adjust=True)
lab = make_labels(px, MAIN, at=find_events(px))
assert lab.attrs.get("holdout_masked") is True
lab = lab[lab["y"].notna()].copy()
assert lab["date"].max() < HOLDOUT, "只用開發期"
lab["date"] = lab["date"].astype("datetime64[ns]")
mk = load_market(["TAIEX", "TPEX", "VIX"])

dates = pd.Series(np.sort(lab["date"].unique()))
vol = pd.Series(asof_series(dates, mk, "TAIEX", "vol20").to_numpy(), index=dates)
vix = pd.Series(asof_series(dates, mk, "VIX", "level").to_numpy(), index=dates)
if ARGS.placebo:                            # 整天一起打亂:同一天還是同一個值,跟結果的關係沒了
    rng = np.random.default_rng(0)
    vol = pd.Series(vol.to_numpy()[rng.permutation(len(vol))], index=dates)
    vix = pd.Series(vix.to_numpy()[rng.permutation(len(vix))], index=dates)
lab["taiex_vol20"] = lab["date"].map(vol)
lab["vix"] = lab["date"].map(vix)
cal = pd.Index(np.sort(px["date"].unique()))
lab["block"] = cal.get_indexer(lab["date"]) // BLOCK
assert (lab["block"] >= 0).all()
lab["year"] = lab["date"].dt.year
lab["y"] = lab["y"].astype(float)
lab["fell"] = (lab["outcome"] == "fell_first").astype(float)
lab["rose"] = (lab["outcome"] == "rose_first").astype(float)
lab["neither"] = lab["outcome"].isin(["neither_lower", "neither_higher"]).astype(float)
OUTS = {"y": "反轉(主標籤)", "fell": "先跌 10%", "rose": "先漲 10%", "neither": "都沒碰到"}


def hi_minus_lo_w(df, t3, out, w):
    """高 − 低:點估計和每一次重抽的值(w = 每 20 個交易日一塊的多項分配權重)。"""
    lo_m, hi_m = t3 == 0, t3 == 2
    blk = pd.factorize(df["block"])[0]
    nb = blk.max() + 1
    v = df[out].to_numpy(float)
    b = (w @ np.bincount(blk, v * hi_m, nb)) / (w @ np.bincount(blk, hi_m.astype(float), nb)) \
        - (w @ np.bincount(blk, v * lo_m, nb)) / (w @ np.bincount(blk, lo_m.astype(float), nb))
    return v[hi_m].mean() - v[lo_m].mean(), b


def weights(df, seed=0):
    nb = pd.factorize(df["block"])[0].max() + 1
    return np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT)


DROPPED = []                                   # 重抽時有一組沒抽到事件(比例是 NaN)而被丟掉的次數


def ci(b):
    DROPPED.append(int(np.isnan(b).sum()))
    return np.nanpercentile(b, [2.5, 97.5])


def pp(d, lohi):
    return f"{100 * d:+5.1f} 個百分點 [{100 * lohi[0]:+.1f}, {100 * lohi[1]:+.1f}]"


def tertiles(x):
    return pd.qcut(x.rank(method="first"), 3, labels=False).to_numpy()


# ---------------------------------------------------------------- 1. 大盤波動三等分(描述)
def report_period(name, lo, hi, col, label, dev_cut=None):
    per = lab[(lab["date"] >= lo) & (lab["date"] <= hi)]
    df = per[per[col].notna()].copy()
    t3 = tertiles(df[col])
    cuts = [df[col].to_numpy()[t3 == k].max() for k in (0, 1)]
    w = weights(df)
    print(f"\n## {name}:{label}(事件 {len(df):,} 個、沒有值 {per[col].isna().sum():,} 個;切點 {cuts[0]:.4g} / {cuts[1]:.4g})")
    print("  各組事件數 低/中/高 = " + " / ".join(f"{int((t3 == k).sum()):,}" for k in (0, 1, 2)))
    for out, nm in OUTS.items():
        rates = [df[out].to_numpy()[t3 == k].mean() for k in (0, 1, 2)]
        dd, b = hi_minus_lo_w(df, t3, out, w)
        print(f"  {nm:10s} 低/中/高 = " + " / ".join(f"{r:.1%}" for r in rates) + f";高 − 低 {pp(dd, ci(b))}")
    if dev_cut is not None:                  # 附報:用探索那幾年的切點,只看波動真的很高的事件
        dv = lab[(lab["date"] >= dev_cut[0]) & (lab["date"] <= dev_cut[1])][col].dropna().to_numpy()
        c1, c2 = np.quantile(dv, 1 / 3), np.quantile(dv, 2 / 3)
        x = df[col].to_numpy()
        t3d = np.where(x < c1, 0, np.where(x >= c2, 2, 1))
        share = [np.mean(t3d == k) for k in (0, 1, 2)]
        parts = []
        for out in ("y", "fell"):
            if (t3d == 0).any() and (t3d == 2).any():
                dd, b = hi_minus_lo_w(df, t3d, out, weights(df))
                parts.append(f"{OUTS[out]} {pp(dd, ci(b))}")
        print(f"  附報:用 {dev_cut[0][:4]}–{dev_cut[1][:4]} 的切點({c1:.4g} / {c2:.4g}),低/中/高占 "
              + " / ".join(f"{s:.0%}" for s in share) + f"(高 {int((t3d == 2).sum()):,} 個);高 − 低:" + ";".join(parts))
    yl = []
    for yr, q in df.groupby("year"):
        hi_, lo_ = q[col] >= q[col].quantile(2 / 3), q[col] <= q[col].quantile(1 / 3)
        yl.append(f"{yr} {100 * (q.loc[hi_, 'y'].mean() - q.loc[lo_, 'y'].mean()):+.1f}/"
                  f"{100 * (q.loc[hi_, 'fell'].mean() - q.loc[lo_, 'fell'].mean()):+.1f}")
    print("  逐年(年內三等分)高 − 低(反轉 / 先跌 10%):" + "  ".join(yl))


print(f"開發期有標籤的事件 {len(lab):,} 個({lab['date'].min().date()} ~ {lab['date'].max().date()})"
      + (";🔴 --placebo:大盤波動整天打亂,結果沒有意義" if ARGS.placebo else ""))
print("\n# 1. 大盤波動三等分")
report_period("2019–2023(探索的年份)", "2019-01-01", "2023-12-31", "taiex_vol20", "加權指數近 20 天波動")
report_period("2016–2018(確認的年份)", "2016-01-01", "2018-12-31", "taiex_vol20", "加權指數近 20 天波動",
              dev_cut=("2019-01-01", "2023-12-31"))
report_period("2016–2018(確認的年份)", "2016-01-01", "2018-12-31", "vix", "VIX(只附報)")

# ---------------------------------------------------------------- 2. 扣掉大盤的標籤
d = _prepare(px)                                       # 跟 make_labels 同一份價格列:事件那列 r = t+1,窗 = r+1 … r+H
d = d.merge(px[["code", "date", "market"]], on=["code", "date"], how="left", validate="one_to_one")
key = d[["code", "date"]].reset_index().rename(columns={"index": "_row"})
ev = lab.merge(key, on=["code", "date"], how="left", validate="one_to_one")
assert ev["_row"].notna().all()
r = ev["_row"].to_numpy(int)
assert (d["_left"].to_numpy()[r] >= H).all()
mk_close = {s: mk[mk["series"] == s].assign(date=lambda x: x["date"].astype("datetime64[ns]")).set_index("date")["close"]
            for s in ("TAIEX", "TPEX")}
ddate = d["date"].astype("datetime64[ns]")
idx_tw = ddate.map(mk_close["TAIEX"]).to_numpy(float)
idx_tp = ddate.map(mk_close["TPEX"]).to_numpy(float)
mkt = d["market"].to_numpy()[r]
assert set(np.unique(mkt)) <= {"TWSE", "TPEX"}, set(np.unique(mkt))
use_tp = mkt == "TPEX"
K = np.arange(H + 1)
rows = r[:, None] + K[None, :]
assert (d["code"].to_numpy()[rows] == d["code"].to_numpy()[r][:, None]).all(), "窗跨到別檔股票"
c = d["adj_close"].to_numpy(float)[rows]
idx = np.where(use_tp[:, None], idx_tp[rows], idx_tw[rows])
assert np.isfinite(idx).all(), "有交易日找不到指數收盤"
# 防呆(審查低-3):抽樣核對每個事件用的指數 = 事件那天的市場,而且每一天的指數值就是同一天的收盤
_chk = np.random.default_rng(0).choice(len(r), size=min(500, len(r)), replace=False)
for i in _chk:
    s_name = "TPEX" if mkt[i] == "TPEX" else "TAIEX"
    want = mk_close[s_name].reindex(ddate.to_numpy()[rows[i]]).to_numpy(float)
    assert np.allclose(idx[i], want), f"第 {i} 個事件的指數對不上"


def ew_index(market_name):
    """附報(c):同一市場所有股票還原價的等權報酬指數。只用前一個交易日也有成交的股票算當天報酬(含股利)。"""
    day_pos = pd.Series(np.arange(len(cal)), index=cal.astype("datetime64[ns]"))
    g = d[["code", "adj_close", "market"]].copy()
    g["pos"] = ddate.map(day_pos).to_numpy()
    same = g["code"].eq(g["code"].shift(1)) & g["pos"].sub(g["pos"].shift(1)).eq(1)
    g["ret"] = np.where(same, g["adj_close"] / g["adj_close"].shift(1) - 1, np.nan)
    m = g[(g["market"] == market_name) & g["ret"].notna()].groupby("pos")["ret"].mean()
    lvl = np.cumprod(1 + m.reindex(np.arange(len(cal))).fillna(0.0).to_numpy())
    return pd.Series(lvl, index=cal.astype("datetime64[ns]"))


ew = {mname: ddate.map(ew_index(mname)).to_numpy(float) for mname in ("TWSE", "TPEX")}
idx_ew = np.where(use_tp[:, None], ew["TPEX"][rows], ew["TWSE"][rows])
assert np.isfinite(idx_ew).all()


def triple_barrier(p):
    """主標籤的規則(同 make_labels):以第 0 欄為起點,第 1..H 欄先碰 −10% 記 1、先碰 +10% 記 0,都沒碰到看最後一天。"""
    base = p[:, 0]
    first_up = np.zeros(len(p), int)
    first_dn = np.zeros(len(p), int)
    for k in range(1, H + 1):
        hit_up = p[:, k] / base >= 1 + MAIN.up - TIE_TOL
        hit_dn = p[:, k] / base <= 1 - MAIN.down + TIE_TOL
        first_up[(first_up == 0) & hit_up] = k
        first_dn[(first_dn == 0) & hit_dn] = k
    up = (first_up > 0) & ((first_dn == 0) | (first_up < first_dn))
    dn = (first_dn > 0) & ((first_up == 0) | (first_dn < first_up))
    end = p[:, H] / base - 1
    return np.where(dn, 1, np.where(up, 0, (end <= 0).astype(int))), dn, up


y_abs, dn_abs, up_abs = triple_barrier(c)
assert (y_abs == ev["y"].to_numpy(int)).all(), "重算的主標籤跟 make_labels 不一樣(先停)"
assert (dn_abs == (ev["outcome"] == "fell_first").to_numpy()).all()
y_rel, dn_rel, up_rel = triple_barrier(c / idx)
ev["y_rel"] = y_rel.astype(float)
ev["fell_rel"] = dn_rel.astype(float)
ev["rose_rel"] = up_rel.astype(float)
ev["idx_ret20"] = idx[:, H] / idx[:, 0] - 1
y_ew, dn_ew, up_ew = triple_barrier(c / idx_ew)
ev["y_ew"] = y_ew.astype(float)
ev["fell_ew"] = dn_ew.astype(float)
win_month = pd.DatetimeIndex(ddate.to_numpy()[rows[:, 1:]].ravel()).month.to_numpy().reshape(len(r), H)
ev["win_jun_sep"] = ((win_month >= 6) & (win_month <= 9)).any(axis=1).astype(float)

df = ev[ev["taiex_vol20"].notna()].copy()
t3 = tertiles(df["taiex_vol20"])
w = weights(df)
print("\n# 2. 扣掉大盤的標籤(開發期 2016–2023,三等分在整個開發期一起切)")
print(f"  事件 {len(df):,} 個(上市 {int((~use_tp[ev['taiex_vol20'].notna().to_numpy()]).sum()):,}、"
      f"上櫃 {int(use_tp[ev['taiex_vol20'].notna().to_numpy()].sum()):,});各組 低/中/高 = "
      + " / ".join(f"{int((t3 == k).sum()):,}" for k in (0, 1, 2)))
cut = [df["taiex_vol20"].to_numpy()[t3 == k].max() for k in (0, 1)]
print(f"  因為沒有大盤波動值(2016 年初前 20 個交易日)排除 {int(ev['taiex_vol20'].isna().sum())} 個;"
      f"切點 {cut[0]:.4g} / {cut[1]:.4g}")
print(f"  兩種標籤不一樣的事件:{(df['y'] != df['y_rel']).mean():.1%};反轉比例 股價本身 {df['y'].mean():.1%}、"
      f"扣掉大盤 {df['y_rel'].mean():.1%}、扣掉等權報酬指數(附報) {df['y_ew'].mean():.1%}")
print("  標籤窗碰到 6–9 月(除息旺季)的事件比例 低/中/高 = "
      + " / ".join(f"{df['win_jun_sep'].to_numpy()[t3 == k].mean():.1%}" for k in (0, 1, 2)))
res = {}
for out, nm in (("y", "反轉:股價本身"), ("y_rel", "反轉:扣掉大盤"), ("fell", "先跌 10%:股價本身"),
                ("fell_rel", "先跌 10%:扣掉大盤"), ("rose", "先漲 10%:股價本身"), ("rose_rel", "先漲 10%:扣掉大盤"),
                ("y_ew", "反轉:扣等權指數(附)"), ("fell_ew", "先跌:扣等權指數(附)")):
    rates = [df[out].to_numpy()[t3 == k].mean() for k in (0, 1, 2)]
    dd, b = hi_minus_lo_w(df, t3, out, w)
    res[out] = (dd, b)
    print(f"  {nm:16s} 低/中/高 = " + " / ".join(f"{x:.1%}" for x in rates) + f";高 − 低 {pp(dd, ci(b))}")
for a, bname, nm in (("y", "y_rel", "反轉"), ("fell", "fell_rel", "先跌 10%"), ("y", "y_ew", "反轉(附報,等權報酬指數)")):
    dd = res[bname][0] - res[a][0]
    print(f"  {nm}:扣掉大盤 − 股價本身 的高 − 低差 {pp(dd, ci(res[bname][1] - res[a][1]))}")
rates = [df["idx_ret20"].to_numpy()[t3 == k].mean() for k in (0, 1, 2)]
dd, b = hi_minus_lo_w(df, t3, "idx_ret20", w)
print("  (機制)之後 20 天指數本身的平均報酬 低/中/高 = " + " / ".join(f"{x:+.2%}" for x in rates)
      + f";高 − 低 {pp(dd, ci(b))}")
print("  逐年(整個開發期的切點)高 − 低 反轉:股價本身 / 扣掉大盤(各組事件數 高/低):")
for yr, q in df.assign(t3=t3).groupby("year"):
    hi_, lo_ = q["t3"] == 2, q["t3"] == 0
    if hi_.sum() == 0 or lo_.sum() == 0:
        print(f"    {yr}  高或低沒有事件(高 {int(hi_.sum())}、低 {int(lo_.sum())})")
        continue
    print(f"    {yr}  {100 * (q.loc[hi_, 'y'].mean() - q.loc[lo_, 'y'].mean()):+6.1f} / "
          f"{100 * (q.loc[hi_, 'y_rel'].mean() - q.loc[lo_, 'y_rel'].mean()):+6.1f}   ({int(hi_.sum())}/{int(lo_.sum())})")

def verdict(da, lo_a, hi_a, dr, lo_r, hi_r):
    """先寫好的規則(附註 1:「不到一半」= dr > da / 2,da 是負的;dr 變號也算)。"""
    if da < 0 and hi_a < 0 and lo_r <= 0 <= hi_r and dr > da / 2:
        return "主要是大盤帶動"
    if hi_r < 0:
        return "扣掉大盤之後還在:個股本身也比較少反轉"
    return "分不出來"


da, ba = res["y"]
lo_a, hi_a = ci(ba)
for key_, nm in (("y_rel", "扣掉大盤(加權/櫃買指數,主要)"), ("y_ew", "扣掉大盤(等權報酬指數,附報)")):
    dr, br = res[key_]
    lo_r, hi_r = ci(br)
    lo_d, hi_d = ci(br - ba)
    print(f"\n→ 判讀 {nm}:股價本身 {pp(da, (lo_a, hi_a))};扣掉大盤 {pp(dr, (lo_r, hi_r))};"
          f"差中差 {pp(dr - da, (lo_d, hi_d))} → {verdict(da, lo_a, hi_a, dr, lo_r, hi_r)}"
          + (" (--placebo,沒有意義)" if ARGS.placebo else ""))
print(f"\n(重抽 {N_BOOT} 次裡,某一組沒抽到事件而被丟掉的次數:各個區間最多 {max(DROPPED)} 次)")
