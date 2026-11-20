"""方向與加速度(225 個)有沒有比凍結的 66 個好?開發期三級判準 + 2017–2018 往回測。結果見 docs/DYNAMICS_CHECK.md。

    pip install -e ".[models]"
    python notebooks/danny/dynamics_check.py             # 開發期:驗證 2021、2022、2023,四組新特徵(約 3 分鐘)
    python notebooks/danny/dynamics_check.py --confirm   # 往回測:2019–2023 訓練、測 2017–2018(約 2 分鐘)
    python notebooks/danny/dynamics_check.py --quick     # 只測程式:開發期只跑「全部 159 個」、對照組 1 個種子

新特徵(`twrisk.features.dynamics`):凍結的 66 個特徵各自的「近 5 天變化」(方向)和「變化的變化」(加速度)= 132 個,
加上大盤 9 個指標的水準、方向、加速度 = 27 個,一共 159 個;加上原本的 66 個 = 225 個。

開發期(預設):walk_forward 三輪(驗證 2021、2022、2023,訓練從 2016 起),比四組 ——
  M0 大盤水準 9、M1 大盤 27、S1 個股方向+加速度 132、ALL 全部 159。
  對照組 = 新特徵在事件之間各自打亂(4 個種子);區間 = 每 20 個交易日一塊重抽 1000 次。
  三級判準(事先講好的,docs/DYNAMICS_CHECK.md):
    有幫助     = 三年平均差 > 0、三年平均差的 90% 區間下界 > 0、贏對照組、最差一年 ≥ −0.01
    可能有幫助 = 三年平均差 > 0、贏對照組、最差一年 ≥ −0.01(區間含 0)
    沒幫助     = 其他
  另外印 try_features.py 的「三條都過」舊判準,和拆解(同一天挑股票 vs 挑日子)。

往回測(--confirm):探索時資料從 2019 年才開始,2016–2018 是後來補的年份。用 2019–2023 訓練、測 2017–2018(判定),
  2016、2016–2018 只附報(2016 年 52 週的特徵整年是空值)。訓練事件的預測日要晚於所有確認事件的標籤期間結束日
  (清掉結果期間重疊的)。判定:B − A > 0 且 95% 區間下界 > 0 → 確認變好;> 0 但區間含 0 → 方向一致、證據不夠;
  其他(或沒贏對照組)→ 沒有確認。

🔴 只看開發期 2016–2023。測試期 2024–2026 這支不會跑(2024 以後的標籤本來就是遮掉的)。
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from margin_and_mars import Ensemble, lightgbm
from try_features import build_data
from twdata import load_prices
from twrisk.features import (BREADTH_FEATURES, DYNAMICS_FEATURES, FROZEN_66, STOCK_DYNAMICS, dynamics_features,
                             margin_features, technical_features)
from twrisk.features.dynamics import BREADTH_LEVEL
from twrisk.labels import find_events
from twrisk.splits import walk_forward

if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,特殊符號換成 ?,不會跑完才當掉
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

BASE, NEW = list(FROZEN_66), list(DYNAMICS_FEATURES)
ALL = BASE + NEW                                       # 225 個
N_BOOT, BLOCK = 1000, 20
EXPECT_A = {2021: 0.580, 2022: 0.570, 2023: 0.572}     # 凍結模型的開發期(docs/MODEL_COMPARISON.md)
DEV_END, HOLDOUT = pd.Timestamp("2023-12-31"), pd.Timestamp("2024-01-01")
CONFIRM = dict(train_start="2019-01-01",
               windows={"判定 2017–2018": ("2017-01-01", "2018-12-31"),
                        "附報 2016": ("2016-01-01", "2016-12-31"),
                        "附報 2016–2018": ("2016-01-01", "2018-12-31")},
               primary="判定 2017–2018")


def auc(y, s):
    return roc_auc_score(y, s)


# ---------------------------------------------------------------- 資料
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """事件 + 主標籤(2024 以後遮掉)+ 225 個特徵 + 區塊編號。"""
    px = load_prices(adjust=True, with_margin=True)
    tech, marg = technical_features(px), margin_features(px)
    new = dynamics_features(px, at=find_events(px), tech=tech, margin=marg)
    data = build_data(px, new, tech=tech)
    assert data.loc[data["date"] >= HOLDOUT, "y"].isna().all(), "2024 以後不該有標籤"
    cal = pd.Index(np.sort(px["date"].unique()))
    data["block"] = cal.get_indexer(data["date"]) // BLOCK          # 每 20 個交易日一塊(從資料第一天起算)
    assert (data["block"] >= 0).all()
    return px, data


# ---------------------------------------------------------------- 區間
def block_ci(y, a, b, blk, seed=0, levels=(2.5, 97.5)):
    """AUROC(b) − AUROC(a) 的區塊重抽百分位:整塊抽回來、重算 AUROC。"""
    groups = [np.flatnonzero(blk == k) for k in np.unique(blk)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        ii = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if y[ii].min() != y[ii].max():
            out.append(auc(y[ii], b[ii]) - auc(y[ii], a[ii]))
    return np.percentile(out, levels)


def mean_ci(per, seed=0):
    """三年平均差的區間:一個亂數產生器,每次三年依序各自按區塊重抽,三年的差取平均。per = [(y, a, b, blk), ...]"""
    rng = np.random.default_rng(seed)
    groups = [[np.flatnonzero(blk == k) for k in np.unique(blk)] for (_, _, _, blk) in per]
    out = []
    for _ in range(N_BOOT):
        diffs = []
        for (y, a, b, _), gr in zip(per, groups):
            ii = np.concatenate([gr[k] for k in rng.integers(0, len(gr), len(gr))])
            diffs.append(auc(y[ii], b[ii]) - auc(y[ii], a[ii]))
        out.append(np.mean(diffs))
    return np.percentile(out, [5, 95]), np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- 拆解:同一天挑股票 vs 挑日子
def within_day(y, s, d):
    """只比同一天的事件:每天的 Mann-Whitney 加總(= 只看同一天內排得對不對)。"""
    num = den = 0.0
    for _, ix in pd.Series(np.arange(len(y))).groupby(d):
        ix = ix.to_numpy()
        yy, ss = y[ix], s[ix]
        n1 = yy.sum()
        n0 = len(yy) - n1
        if n1 and n0:
            r = rankdata(ss)
            num += r[yy == 1].sum() - n1 * (n1 + 1) / 2
            den += n1 * n0
    return num / den


def day_mean(y, s, d):
    """每天的分數換成那天的平均:只剩「挑日子」(哪幾天比較會反轉)。"""
    return auc(y, pd.Series(s).groupby(d).transform("mean").to_numpy())


def shuffle_cols(df, cols, rng):
    out = df.copy()
    out[cols] = df[cols].to_numpy()[rng.permutation(len(df))]
    return out


def day_shuffle(df, cols, rng):
    """大盤欄位按日期整天換:同一天仍是同一個值,但換成別的日子的。"""
    by = df.groupby("date")[cols].first()
    u = by.index.to_numpy()
    donor = dict(zip(u, rng.permutation(u)))
    out = df.copy()
    out[cols] = by.loc[df["date"].map(donor).to_numpy()].to_numpy()
    return out


# ---------------------------------------------------------------- 開發期
def run_dev(data: pd.DataFrame, quick: bool):
    arms = ({"ALL 全部 159": NEW} if quick else
            {"M0 大盤水準 9": list(BREADTH_LEVEL), "M1 大盤水準+方向+加速度 27": list(BREADTH_FEATURES),
             "S1 個股方向+加速度 132": list(STOCK_DYNAMICS), "ALL 全部 159": NEW})
    seeds = (0,) if quick else (0, 1, 2, 3)
    res = {k: {"per": [], "yr": [], "plc": []} for k in arms}
    m01 = {"per": [], "yr": []}
    a_auc, decomp = [], []
    for name, tr_m, va_m in walk_forward(data):
        yr = int(name[-4:])
        tr, va = data[tr_m], data[va_m]
        y, blk, dates = va["y"].astype(int).to_numpy(), va["block"].to_numpy(), va["date"].to_numpy()
        sA = Ensemble(lightgbm, BASE).fit(tr).score(va)
        a_auc.append(auc(y, sA))
        if abs(a_auc[-1] - EXPECT_A[yr]) >= 0.0006:
            raise SystemExit(f"🔴 {yr} 凍結模型 {a_auc[-1]:.4f},應該是 {EXPECT_A[yr]:.3f}:資料包或程式不對,先停下來")
        scores = {}
        for arm, cols in arms.items():
            sB = Ensemble(lightgbm, BASE + cols).fit(tr).score(va)
            scores[arm] = sB
            P = []
            for sd in seeds:
                rng = np.random.default_rng(500 * yr + sd)
                trs, vas = tr.copy(), va.copy()
                trs[cols] = tr[cols].to_numpy()[rng.permutation(len(tr))]
                vas[cols] = va[cols].to_numpy()[rng.permutation(len(va))]
                P.append(auc(y, Ensemble(lightgbm, BASE + cols).fit(trs).score(vas)) - auc(y, sA))
            lo, hi = block_ci(y, sA, sB, blk)
            res[arm]["per"].append((y, sA, sB, blk))
            res[arm]["yr"].append((yr, auc(y, sB), auc(y, sB) - auc(y, sA), lo, hi))
            res[arm]["plc"].append(float(np.mean(P)))
        if not quick:
            m0, m1 = scores["M0 大盤水準 9"], scores["M1 大盤水準+方向+加速度 27"]
            m01["per"].append((y, m0, m1, blk))
            m01["yr"].append((yr, auc(y, m1) - auc(y, m0)))
        sB = scores["ALL 全部 159"]
        decomp.append((yr, within_day(y, sA, dates), within_day(y, sB, dates), day_mean(y, sA, dates), day_mean(y, sB, dates)))
        print(f"{yr} 算完(訓練 {int(tr_m.sum()):,}、驗證 {int(va_m.sum()):,};新特徵空值:個股 "
              f"{va[STOCK_DYNAMICS].isna().mean().mean():.1%}、大盤 {va[BREADTH_FEATURES].isna().mean().mean():.1%})")

    print("\n## 開發期 AUROC(主標籤);A = 凍結的 66 個:" + "  ".join(f"{a:.3f}" for a in a_auc)
          + f"  平均 {np.mean(a_auc):.3f}(重現 docs/MODEL_COMPARISON.md)")
    for arm in arms:
        r = res[arm]
        diffs = [x[2] for x in r["yr"]]
        m, worst, plc = float(np.mean(diffs)), min(diffs), float(np.mean(r["plc"]))
        (lo90, _), (lo95, hi95) = mean_ci(r["per"])
        if m > 0 and lo90 > 0 and m > plc and worst >= -0.01:
            grade = "有幫助"
        elif m > 0 and m > plc and worst >= -0.01:
            grade = "可能有幫助"
        else:
            grade = "沒幫助"
        old = all(x > 0 for x in diffs) and sum(x[3] > 0 for x in r["yr"]) >= 2 and m > plc
        print(f"\n  {arm}")
        print("    各年:" + "   ".join(f"{yr} {a:.3f}(差 {d:+.3f} [{lo:+.3f}, {hi:+.3f}])" for yr, a, d, lo, hi in r["yr"]))
        print(f"    三年平均差 {m:+.4f}  90% 區間下界 {lo90:+.4f}  95% 區間 [{lo95:+.4f}, {hi95:+.4f}]  "
              f"對照組平均 {plc:+.4f}  最差一年 {worst:+.3f}")
        print(f"    → 三級判準:{grade}   (try_features 的三條:{'都過' if old else '沒過'})")
    if not quick:
        (lo90, _), (lo95, hi95) = mean_ci(m01["per"])
        print("\n  M1 − M0(大盤的方向+加速度,在大盤水準之外多出來的):" + "  ".join(f"{yr} {d:+.3f}" for yr, d in m01["yr"])
              + f"  平均 {np.mean([x[1] for x in m01['yr']]):+.4f}  90% 下界 {lo90:+.4f}  95% [{lo95:+.4f}, {hi95:+.4f}]")
    print("\n## 拆解(全部 159 個):同一天挑股票 vs 挑日子")
    print(f"  {'年':6s}{'同一天 A':>10s}{'同一天 B':>10s}{'挑日子 A':>10s}{'挑日子 B':>10s}")
    for yr, wa, wb, da, db in decomp:
        print(f"  {yr:<6d}{wa:10.3f}{wb:10.3f}{da:10.3f}{db:10.3f}")
    if quick:
        print("\n(--quick:只測程式,數字不拿來做決定)")


# ---------------------------------------------------------------- 往回測 2017–2018
def run_confirm(px: pd.DataFrame, data: pd.DataFrame):
    cfg = CONFIRM
    ev = data.reset_index(drop=True)
    wins = {k: ((ev["date"] >= a) & (ev["date"] <= b) & ev["y"].notna()).to_numpy() for k, (a, b) in cfg["windows"].items()}
    any_test = np.logical_or.reduce(list(wins.values()))
    last_end = ev.loc[any_test, "label_end"].max()
    tr = ((ev["date"] >= cfg["train_start"]) & (ev["label_end"] <= DEV_END) & ev["y"].notna()
          & (ev["date"] > last_end)).to_numpy()
    assert not (tr & any_test).any()
    assert ev.loc[tr, "date"].min() > ev.loc[any_test, "label_end"].max()
    assert ev.loc[tr, "label_end"].max() <= DEV_END and ev.loc[any_test, "date"].max() < HOLDOUT
    trd = ev[tr].reset_index(drop=True)
    ted = ev[any_test].reset_index(drop=True)
    wmask = {k: v[any_test] for k, v in wins.items()}
    print(f"往回測:訓練 {len(trd):,} 個事件(預測日 {trd['date'].min():%Y-%m-%d} ~ {trd['date'].max():%Y-%m-%d};"
          f"確認事件的標籤期間最晚到 {last_end:%Y-%m-%d},之前的都清掉);訓練反轉比例 {trd['y'].mean():.1%}")

    sA = Ensemble(lightgbm, BASE).fit(trd).score(ted)
    sB = Ensemble(lightgbm, ALL).fit(trd).score(ted)
    y_all = ted["y"].astype(int).to_numpy()

    def top20(y_, s_):
        return y_[s_ >= np.quantile(s_, 0.8)].mean()

    print("\n## AUROC(主標籤);B − A 的區間:每 20 個交易日一塊重抽 1000 次")
    for k, m in wmask.items():
        y, a, b, blk = y_all[m], sA[m], sB[m], ted.loc[m, "block"].to_numpy()
        lo95, hi95, lo90, hi90 = block_ci(y, a, b, blk, levels=(2.5, 97.5, 5, 95))
        print(f"  {k}:{m.sum():,} 個,反轉 {y.mean():.1%}")
        print(f"    A 凍結 66 個 {auc(y, a):.3f}   B 225 個 {auc(y, b):.3f}   B − A {auc(y, b) - auc(y, a):+.4f}  "
              f"95% [{lo95:+.4f}, {hi95:+.4f}]  90% [{lo90:+.4f}, {hi90:+.4f}]")
        print(f"    分數最高 20% 的反轉率:A {top20(y, a):.1%}  B {top20(y, b):.1%}(全部 {y.mean():.1%})")
        yrs = ted.loc[m, "date"].dt.year.to_numpy()
        for v in sorted(set(yrs)):
            mm = yrs == v
            lo, hi = block_ci(y[mm], a[mm], b[mm], blk[mm])
            print(f"    {v}:{mm.sum():,} 個  A {auc(y[mm], a[mm]):.3f}  B {auc(y[mm], b[mm]):.3f}"
                  f"  B − A {auc(y[mm], b[mm]) - auc(y[mm], a[mm]):+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    pm = wmask[cfg["primary"]]
    tp = ted[pm].reset_index(drop=True)
    y, a, b = y_all[pm], sA[pm], sB[pm]
    dates = tp["date"].to_numpy()
    pa = []
    for sd in range(4):                       # 對照組:159 欄在事件之間整列打亂
        rng = np.random.default_rng(1700 + sd)
        trs, tes = trd.copy(), tp.copy()
        trs[NEW] = trd[NEW].to_numpy()[rng.permutation(len(trd))]
        tes[NEW] = tp[NEW].to_numpy()[rng.permutation(len(tp))]
        pa.append(auc(y, Ensemble(lightgbm, ALL).fit(trs).score(tes)))
    qa = []
    for sd in range(4):                       # 整天一起換:大盤 27 欄換成別的日子的
        rng = np.random.default_rng(1900 + sd)
        qa.append(auc(y, Ensemble(lightgbm, ALL).fit(day_shuffle(trd, BREADTH_FEATURES, rng))
                      .score(day_shuffle(tp, BREADTH_FEATURES, rng))))
    d = auc(y, b) - auc(y, a)
    lo95, hi95, _, _ = block_ci(y, a, b, tp["block"].to_numpy(), levels=(2.5, 97.5, 5, 95))
    plc = np.mean(pa) - auc(y, a)
    print(f"\n## {cfg['primary']}:對照組與拆解")
    print("  對照組(159 欄整列打亂,4 種子):" + " ".join(f"{v:.3f}" for v in pa) + f";平均 − A = {plc:+.4f}")
    print("  整天一起換的對照組(大盤 27 欄按日期打亂,4 種子):" + " ".join(f"{v:.3f}" for v in qa)
          + f";B − 它 = {auc(y, b) - np.mean(qa):+.4f}(真的大盤時機多出來的)")
    print(f"  {'':12s}{'整體':>8s}{'同一天挑股票':>14s}{'挑日子':>10s}")
    for name, s in (("A 凍結 66", a), ("B 225", b)):
        print(f"  {name:12s}{auc(y, s):8.3f}{within_day(y, s, dates):14.3f}{day_mean(y, s, dates):10.3f}")
    dt = tp["date"]
    half = (dt.dt.year.astype(str) + np.where(dt.dt.month <= 6, "上", "下")).to_numpy()
    qtr = dt.dt.to_period("Q").astype(str).to_numpy()
    print("  逐半年 B − A:" + "  ".join(
        f"{h} {auc(y[half == h], b[half == h]) - auc(y[half == h], a[half == h]):+.3f}({(half == h).sum():,})"
        for h in sorted(set(half))))
    print("  拿掉一季的 B − A:" + "  ".join(
        f"−{q} {auc(y[qtr != q], b[qtr != q]) - auc(y[qtr != q], a[qtr != q]):+.3f}" for q in sorted(set(qtr))))
    if d <= plc:
        verdict = "沒有確認(跟多加亂數分不出來)"
    elif d > 0 and lo95 > 0:
        verdict = "確認變好"
    elif d > 0:
        verdict = "方向一致、證據不夠"
    else:
        verdict = "沒有確認"
    print(f"\n→ {cfg['primary']}:B − A = {d:+.4f} 95% [{lo95:+.4f}, {hi95:+.4f}],對照組 − A = {plc:+.4f} → {verdict}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="方向與加速度(225 個)vs 凍結的 66 個 —— 只用開發期")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--confirm", action="store_true", help="往回測:2019–2023 訓練、測 2017–2018")
    g.add_argument("--quick", action="store_true", help="只測程式:開發期只跑全部 159 個、對照組 1 個種子")
    args = ap.parse_args(argv)
    t0 = time.time()
    px, data = load_data()
    dev = data[data["y"].notna()]
    print(f"事件 {len(data):,} 個;有標籤的(2016–2023){len(dev):,} 個,反轉 {dev['y'].mean():.1%}"
          f"(資料包 e0d7b104ee98 應該是 21,498 個、53.6%);新特徵 {len(NEW)} 個,加上原本的 = {len(ALL)} 個")
    if args.confirm:
        run_confirm(px, data)
    else:
        run_dev(data, args.quick)
    print(f"\n(花了 {time.time() - t0:.0f} 秒)")


if __name__ == "__main__":
    main()
