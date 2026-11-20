"""報告設定再檢查(只用開發期):調參、樣本權重、門檻與機率、多兩個驗證年、分數的實際意義。結果見 docs/SETTINGS_CHECK.md。

    pip install -e ".[models]"
    python notebooks/danny/settings_check.py           # 正式:外層 2021、2022、2023,調參 40 組(約 10 分鐘)
    python notebooks/danny/settings_check.py --quick   # 只測程式:外層 2019、2020,調參 4 組(約 1 分鐘)

1. 調參(S1):LightGBM 隨機搜尋 40 組(第 0 組 = 凍結參數),巢狀:外層年 Y 只用 Y−2、Y−1 兩年挑參數
   (Bergstra & Bengio 2012;Cawley & Talbot 2010;Gu, Kelly & Xiu 2020)
2. 樣本權重(S2):事件的標籤期間會重疊,用「平均獨特性」加權(López de Prado 2018 第 4 章),對照組 = 權重打亂
3. 門檻與機率(S3):門檻用過去兩年的分數決定(平衡正確率最高 / 前 20%),報 MCC、平衡正確率(Chicco & Jurman 2020);
   F1 為什麼不適合(Lipton et al. 2014);機率校準與 Brier 分數(Niculescu-Mizil & Caruana 2005)
4. 多兩個驗證年(S4):2019、2020 也跟跌幅規則比
5. 實際意義(C1):模型分數十等分(切點只用過去的分數)之後 20 天的結果
6. 顯著性:十等分最危險兩組 vs 最安全兩組、MCC、開發期每年「主模型 − 跌幅規則」的區間(每 20 個交易日一塊重抽)

判準和程式都在跑之前登記(docs/SETTINGS_CHECK.md「怎麼測的」)。
🔴 只看開發期 2016–2023。測試期 2024–2026 這支不會跑;不論結果,最終測試凍結的模型不改。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

from margin_and_mars import MARGIN, TECH
from try_features import build_data
from twdata import load_prices
from twrisk.evaluate import bootstrap_ci
from twrisk.labels import MAIN, _prepare, find_events
from twrisk.splits import walk_forward

if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,特殊符號換成 ?,不會跑完才當掉
    sys.stdout.reconfigure(errors="replace", line_buffering=True)
ap = argparse.ArgumentParser(description="報告設定再檢查(只用開發期)")
ap.add_argument("--quick", action="store_true", help="只測程式:外層 2019、2020,調參 4 組")
ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "settings_check",
                help="分數存在哪裡(預設 data/settings_check,不進 git)")
ARGS = ap.parse_args()
MODE, OUT = ("rehearsal" if ARGS.quick else "confirm"), ARGS.out
OUT.mkdir(parents=True, exist_ok=True)
MODES = {"rehearsal": dict(outer=(2019, 2020), n_cfg=4), "confirm": dict(outer=(2021, 2022, 2023), n_cfg=40)}
OUTER, N_CFG = MODES[MODE]["outer"], MODES[MODE]["n_cfg"]
YEARS = sorted({x for Y in OUTER for x in (Y - 2, Y - 1, Y)})    # 要算樣本外分數的年份
COLS = TECH + MARGIN
SEEDS = (0, 1, 2)
N_BOOT, BLOCK, H = 1000, 20, MAIN.horizon
EXPECT_A = {2021: 0.580, 2022: 0.570, 2023: 0.572}               # 開發期的凍結模型(docs/MODEL_COMPARISON.md)
FROZEN = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
              subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0)
pd.set_option("display.width", 200)


# ---------------------------------------------------------------- 資料
px = load_prices(adjust=True, with_margin=True)
evf = find_events(px)
ev = build_data(px)                     # 事件 + 主標籤(2024 起遮掉)+ 凍結的 66 個
ev = ev.merge(evf[["code", "date", "first_drop"]], on=["code", "date"], how="left", validate="one_to_one")
assert ev.loc[ev["date"] >= "2024-01-01", "y"].isna().all(), "測試期的標籤沒有遮掉"

# 價格列(跟 make_labels 同一份 _prepare):事件那一列 r = t+1,區間 r+1 … r+H
d = _prepare(px)
d = d.merge(px[["code", "date", "adj_open"]], on=["code", "date"], how="left", validate="one_to_one")
key = d[["code", "date"]].reset_index().rename(columns={"index": "_row"})
ev = ev.merge(key, on=["code", "date"], how="left", validate="one_to_one")
assert ev["_row"].notna().all()
ev["_row"] = ev["_row"].astype(int)
cal = pd.Index(np.sort(px["date"].unique()))
ev["block"] = cal.get_indexer(ev["date"]) // BLOCK
assert (ev["block"] >= 0).all()

# 持有報酬(C1):t+2 開盤買、t+21 收盤賣(還原價,不扣成本);只算開發期有標籤的列(2024 起 y 是遮掉的,不算)
lab_ok = ev["y"].notna().to_numpy()
r = ev["_row"].to_numpy()
assert (d["_left"].to_numpy()[r[lab_ok]] >= H).all()
open_t2 = d["adj_open"].to_numpy(float)[np.minimum(r + 1, len(d) - 1)]
close_t21 = d["adj_close"].to_numpy(float)[np.minimum(r + H, len(d) - 1)]
ev["hold_ret"] = np.where(lab_ok, close_t21 / open_t2 - 1, np.nan)
assert (d["code"].to_numpy()[np.minimum(r[lab_ok] + H, len(d) - 1)] == ev["code"].to_numpy()[lab_ok]).all()

folds = {}
for X in YEARS:
    (name, tr, va), = walk_forward(ev, valid_years=(X,))
    folds[X] = (tr, va)


def inner_mask(X, Y):
    """內層:X 年的驗證事件,只留 label_end < Y-01-01 的(不碰外層 Y 年的價格)。回傳 X 年驗證列上的布林陣列。"""
    va = folds[X][1]
    return (ev.loc[va, "label_end"] < pd.Timestamp(f"{Y}-01-01")).to_numpy()


def yv(X):
    return ev.loc[folds[X][1], "y"].astype(int).to_numpy()


# ---------------------------------------------------------------- 模型
def make_configs():
    rng = np.random.default_rng(20261118)
    cfgs = [dict(FROZEN)]
    for _ in range(39):
        cfgs.append(dict(
            learning_rate=float(10 ** rng.uniform(np.log10(0.005), np.log10(0.1))),
            n_estimators=int(rng.choice([100, 150, 200, 300, 400, 600, 800, 1000, 1500])),
            num_leaves=int(rng.choice([3, 7, 15, 31, 63])),
            min_child_samples=int(rng.choice([25, 50, 100, 200, 400, 800])),
            subsample=float(rng.uniform(0.5, 1.0)),
            colsample_bytree=float(rng.uniform(0.3, 1.0)),
            reg_lambda=float(10 ** rng.uniform(np.log10(0.01), np.log10(30))),
        ))
    return cfgs


def fit_score(params, tr, va, cols=COLS, w=None):
    """種子 0/1/2 的機率平均(同凍結模型的 Ensemble)。"""
    out = []
    for s in SEEDS:
        m = LGBMClassifier(**params, subsample_freq=1, random_state=s, verbose=-1)
        m.fit(tr[cols], tr["y"].astype(int), sample_weight=w)
        out.append(m.predict_proba(va[cols])[:, 1])
    return np.mean(out, axis=0)


def auc(y, s):
    return roc_auc_score(y, s)


def boot(y, a, b, blk, seed=0):
    """每 20 個交易日一塊重抽:b − a 的 AUROC 差與 95% 區間(同 x2/m2_run.py)。"""
    groups = [np.flatnonzero(blk == k) for k in np.unique(blk)]
    rng = np.random.default_rng(seed)
    diffs = np.full(N_BOOT, np.nan)
    for i in range(N_BOOT):
        ii = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if y[ii].min() != y[ii].max():
            diffs[i] = auc(y[ii], b[ii]) - auc(y[ii], a[ii])
    return auc(y, b) - auc(y, a), *np.nanpercentile(diffs, [2.5, 97.5])


def mean_ci(per, seed=0):
    """三年平均差的區間(同 m7_accel.py / x2):一個亂數產生器,每次三年依序各自按區塊抽,三年的差取平均。"""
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


def verdict(per, diffs, placebo_mean=None):
    mean_d, worst = float(np.mean(diffs)), float(np.min(diffs))
    (lo90, _), (lo95, hi95) = mean_ci(per)
    beat = True if placebo_mean is None else mean_d > placebo_mean
    lvl = ("有幫助" if mean_d > 0 and lo90 > 0 and worst >= -0.01 and beat else
           "可能有幫助" if mean_d > 0 and worst >= -0.01 and beat else "沒幫助")
    return mean_d, worst, lo90, lo95, hi95, lvl


def blk_of(X):
    return ev.loc[folds[X][1], "block"].to_numpy()


# ---------------------------------------------------------------- S1 調參:每一組 × 每一年的樣本外分數
cfgs = make_configs()[:N_CFG]
print("## S1 搜尋的參數組(第 0 組 = 凍結參數)")
print(pd.DataFrame(cfgs).round(4).to_string())
scores = {}
for k, p in enumerate(cfgs):
    for X in YEARS:
        tr, va = folds[X]
        scores[(k, X)] = fit_score(p, ev[tr], ev[va])
    if k == 0 and MODE == "confirm":
        for X, want in EXPECT_A.items():
            got = auc(yv(X), scores[(0, X)])
            assert abs(got - want) < 0.0006, f"凍結參數 {X} = {got:.4f},沒重現 PR #31 的 {want}(先停)"
        print("凍結參數重現 PR #31 開發期:" + " / ".join(f"{X} {auc(yv(X), scores[(0, X)]):.3f}" for X in EXPECT_A),
              flush=True)
    print(f"  第 {k} 組算完", flush=True)

pd.concat([pd.DataFrame({"code": ev.loc[folds[X][1], "code"].to_numpy(), "date": ev.loc[folds[X][1], "date"].to_numpy(),
                         "X": X, "k": k, "score": s}) for (k, X), s in scores.items()]).to_parquet(
    OUT / f"scores_{MODE}.parquet", index=False)

inner = pd.DataFrame([{"Y": Y, "k": k, "inner": np.mean([auc(yv(X)[inner_mask(X, Y)], scores[(k, X)][inner_mask(X, Y)])
                                                          for X in (Y - 2, Y - 1)])}
                      for Y in OUTER for k in range(len(cfgs))])
outer_all = pd.DataFrame([{"Y": Y, "k": k, "outer": auc(yv(Y), scores[(k, Y)])} for Y in OUTER for k in range(len(cfgs))])
tab = inner.merge(outer_all, on=["Y", "k"])
pick = {Y: int(g.sort_values(["inner", "k"], ascending=[False, True])["k"].iloc[0]) for Y, g in tab.groupby("Y")}

print("\n## S1 每個外層年:內層選到的組 vs 凍結參數(AUROC;區間 = 每 20 個交易日一塊重抽 1000 次)")
per, diffs, rows = [], [], []
for Y in OUTER:
    y, a, b, blk = yv(Y), scores[(0, Y)], scores[(pick[Y], Y)], blk_of(Y)
    dd, lo, hi = boot(y, a, b, blk)
    per.append((y, a, b, blk))
    diffs.append(dd)
    g = tab[tab["Y"] == Y]
    rows.append({"外層年": Y, "選到": pick[Y], "選到的內層": g.loc[g["k"] == pick[Y], "inner"].iloc[0],
                 "凍結的內層": g.loc[g["k"] == 0, "inner"].iloc[0], "凍結": auc(y, a), "調參": auc(y, b),
                 "差": f"{dd:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                 "事後最好(上限,不當成績)": f"第 {int(g.loc[g['outer'].idxmax(), 'k'])} 組 {g['outer'].max() - auc(y, a):+.3f}",
                 f"{len(cfgs)} 組外層範圍": f"{g['outer'].min():.3f}～{g['outer'].max():.3f}",
                 f"凍結在 {len(cfgs)} 組的名次": int((g["outer"] > auc(y, a)).sum() + 1)})
print(pd.DataFrame(rows).round(4).to_string(index=False))
mean_d, worst, lo90, lo95, hi95, lvl = verdict(per, diffs)
NY = f"{len(OUTER)} 年"
print(f"  {NY}平均差 {mean_d:+.4f},90% 區間下界 {lo90:+.4f}(95% [{lo95:+.4f}, {hi95:+.4f}]),最差一年 {worst:+.3f} → {lvl}")
print(f"  差 ≥ 0.03 的年數:{sum(x >= 0.03 for x in diffs)}/{len(diffs)}"
      "(照 docs/EVALUATION.md 同一年差不到 0.03 不算實質進步;只決定報告怎麼寫,不改判定)")
for Y in OUTER:
    print(f"  {Y} 選到的參數:{ {k: round(v, 4) for k, v in cfgs[pick[Y]].items()} }")
print("\n  內層分數最高的 5 組(每個外層年):")
for Y, g in tab.groupby("Y"):
    top = g.sort_values(["inner", "k"], ascending=[False, True]).head(5)
    print(f"  {Y}:" + ", ".join(f"第 {int(t.k)} 組 內層 {t.inner:.4f} 外層 {t.outer:.4f}" for t in top.itertuples()))
rk = tab.groupby("Y").apply(lambda g: g["inner"].rank().corr(g["outer"].rank()), include_groups=False)
print(f"  內層 vs 外層的排名相關({len(cfgs)} 組):" + "  ".join(f"{Y} {v:+.2f}" for Y, v in rk.items()))


# ---------------------------------------------------------------- S2 平均獨特性權重
def uniqueness(sub):
    """López de Prado Ch.4:區間 = t+2 … 碰線那天(沒碰到到 t+21),同一檔股票自己的交易日;權重 = 區間內 1/c 的平均。"""
    rows = sub["_row"].to_numpy()
    h = sub["hit_day"].fillna(H).astype(int).to_numpy()
    assert ((h >= 1) & (h <= H)).all()
    n = len(d) + H + 2
    diff = np.zeros(n)
    np.add.at(diff, rows + 1, 1)
    np.add.at(diff, rows + h + 1, -1)
    c = np.cumsum(diff)                                  # 整數相加,沒有誤差
    inv = np.where(c > 0, 1.0 / np.maximum(c, 1), 0.0)
    # 每個事件最多 H 天,直接把區間內的 1/c 加起來(不用全市場的累加和相減,避免四百多萬列的浮點誤差)
    tot = np.zeros(len(rows))
    for k in range(1, H + 1):
        tot += np.where(k <= h, inv[rows + k], 0.0)
    u = tot / h
    assert (c[rows + 1] >= 1).all() and (u > 0).all() and (u <= 1 + 1e-12).all(), (u.min(), u.max())
    return u / u.mean(), u


print("\n## S2 平均獨特性權重(凍結參數;對照組 = 同一組權重在訓練事件之間打亂,四組平均)")
per2, diffs2, plac2, rows2 = [], [], [], []
for Y in OUTER:
    tr, va = folds[Y]
    trd, vad = ev[tr], ev[va]
    assert trd["label_end"].max() < vad["date"].min()
    w, u_raw = uniqueness(trd)
    sW = fit_score(FROZEN, trd, vad, w=w)
    y, a, blk = yv(Y), scores[(0, Y)], blk_of(Y)
    dd, lo, hi = boot(y, a, sW, blk)
    pl = []
    for s in range(4):
        rng = np.random.default_rng(500 * Y + s)
        pl.append(auc(y, fit_score(FROZEN, trd, vad, w=w[rng.permutation(len(w))])) - auc(y, a))
    per2.append((y, a, sW, blk))
    diffs2.append(dd)
    plac2.append(float(np.mean(pl)))
    rows2.append({"外層年": Y, "訓練事件": len(trd), "有重疊(獨特性<1)": float((u_raw < 1 - 1e-12).mean()),
                  "平均獨特性": float(u_raw.mean()),
                  "權重 最小/中位/最大": f"{w.min():.2f}/{np.median(w):.2f}/{w.max():.2f}",
                  "凍結": auc(y, a), "加權": auc(y, sW), "差": f"{dd:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                  "對照組差": f"{np.mean(pl):+.3f}"})
print(pd.DataFrame(rows2).round(4).to_string(index=False))
mean_d2, worst2, lo90_2, lo95_2, hi95_2, lvl2 = verdict(per2, diffs2, placebo_mean=float(np.mean(plac2)))
print(f"  {NY}平均差 {mean_d2:+.4f}(對照組 {np.mean(plac2):+.4f}),90% 區間下界 {lo90_2:+.4f}"
      f"(95% [{lo95_2:+.4f}, {hi95_2:+.4f}]),最差一年 {worst2:+.3f} → {lvl2}")
print(f"  差 ≥ 0.03 的年數:{sum(x >= 0.03 for x in diffs2)}/{len(diffs2)}(只決定報告怎麼寫,不改判定)")


# ---------------------------------------------------------------- S3 門檻與機率(凍結模型)
def drop_sign(X):
    """跌幅規則的方向:在 X 年那一折的訓練期決定(同 feature_free_baselines)。"""
    tr = folds[X][0]
    return 1.0 if auc(ev.loc[tr, "y"].astype(int), ev.loc[tr, "first_drop"]) >= 0.5 else -1.0


def drop_raw(X):
    return ev.loc[folds[X][1], "first_drop"].to_numpy(float)


def drop_scores(X):
    """X 年的跌幅規則分數,方向用 X 年那一折(S4 用)。"""
    return drop_sign(X) * drop_raw(X)


print("\n## 跌幅規則的方向(每一折的訓練期;+ = 第一根跌得越少分數越高,− = 跌得越多分數越高)")
print("  " + "  ".join(f"{X} {'+' if drop_sign(X) > 0 else '−'}" for X in YEARS))


def inner_pool(Y, fn):
    s = np.concatenate([fn(X)[inner_mask(X, Y)] for X in (Y - 2, Y - 1)])
    y = np.concatenate([yv(X)[inner_mask(X, Y)] for X in (Y - 2, Y - 1)])
    return s, y


def thresholds(s_in, y_in):
    cand = np.percentile(s_in, np.arange(1, 100))
    ba = [balanced_accuracy_score(y_in, (s_in >= t).astype(int)) for t in cand]
    return {"T0 = 0.5": 0.5, "T1 平衡正確率": float(cand[int(np.argmax(ba))]), "T2 前 20%": float(np.percentile(s_in, 80))}


def cls_metrics(y, pred):
    return {"標記比例": pred.mean(), "正確率": accuracy_score(y, pred), "平衡正確率": balanced_accuracy_score(y, pred),
            "精確率": precision_score(y, pred, zero_division=0), "召回率": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0), "macro-F1": f1_score(y, pred, average="macro", zero_division=0),
            "MCC": matthews_corrcoef(y, pred)}


model_fn = lambda X: scores[(0, X)]  # noqa: E731
preds = {}
thr_rows = []
for Y in OUTER:
    sY = drop_sign(Y)          # 外層年 Y 的內層和外層都用 Y 那一折訓練期決定的方向(審查第 1 點)
    for who, fn in (("模型", model_fn), ("跌幅規則", lambda X, sY=sY: sY * drop_raw(X))):
        s_in, y_in = inner_pool(Y, fn)
        th = thresholds(s_in, y_in)
        s_out = fn(Y)
        for tname, t in th.items():
            if who == "跌幅規則" and tname == "T0 = 0.5":
                continue
            preds.setdefault((who, tname), []).append((yv(Y), (s_out >= t).astype(int), Y))
            thr_rows.append({"外層年": Y, "誰": who, "門檻": tname, "值": t})
    preds.setdefault(("全部猜反轉", "—"), []).append((yv(Y), np.ones(len(yv(Y)), int), Y))
print("\n## S3 門檻(只用內層兩年的分數決定)")
print(pd.DataFrame(thr_rows).pivot_table(index=["誰", "門檻"], columns="外層年", values="值").round(4).to_string())
rows3 = []
for (who, tname), lst in preds.items():
    y = np.concatenate([a for a, _, _ in lst])
    p = np.concatenate([b for _, b, _ in lst])
    rows3.append({"誰": who, "門檻": tname, "期間": f"{NY}合計", **cls_metrics(y, p)})
    for a, b, Y in lst:
        rows3.append({"誰": who, "門檻": tname, "期間": str(Y), **cls_metrics(a, b)})
t3 = pd.DataFrame(rows3)
print(f"\n## S3 分類指標(外層;{NY}合計)")
print(t3[t3["期間"] == f"{NY}合計"].drop(columns="期間").round(3).to_string(index=False))
print("\n## S3 分類指標(外層逐年)")
print(t3[t3["期間"] != f"{NY}合計"].sort_values(["期間", "誰", "門檻"]).round(3).to_string(index=False))

print("\n## S3 機率:Brier 分數(越低越好;Platt = 內層分數的 logit → 邏輯迴歸)")
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
brow, rel = [], []
for Y in OUTER:
    s_in, y_in = inner_pool(Y, model_fn)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s_in)[:, None], y_in)
    y, s = yv(Y), scores[(0, Y)]
    s_pl = pl.predict_proba(logit(s)[:, None])[:, 1]
    clim = float(ev.loc[folds[Y][0], "y"].astype(int).mean())
    bs = {"原始": np.mean((s - y) ** 2), "Platt": np.mean((s_pl - y) ** 2), "不看特徵(訓練期反轉比例)": np.mean((clim - y) ** 2)}
    brow.append({"外層年": Y, **bs, "原始的技巧分數 1−B/B不看": 1 - bs["原始"] / bs["不看特徵(訓練期反轉比例)"],
                 "Platt 的技巧分數": 1 - bs["Platt"] / bs["不看特徵(訓練期反轉比例)"]})
    cut = np.percentile(s_in, np.arange(10, 100, 10))
    rel.append(pd.DataFrame({"組": np.searchsorted(cut, s, side="right") + 1, "原始": s, "Platt": s_pl, "y": y}))
print(pd.DataFrame(brow).round(4).to_string(index=False))
rel = pd.concat(rel)
print(f"\n## S3 可靠度(外層{NY}合計;按內層分數十等分,1 = 最低)")
print(rel.groupby("組").agg(事件數=("y", "size"), 平均原始機率=("原始", "mean"), 平均Platt機率=("Platt", "mean"),
                           實際反轉=("y", "mean")).round(3).to_string())


# ---------------------------------------------------------------- C1 實際意義
print(f"\n## C1 模型分數十等分(外層{NY}合計;切點 = 內層兩年分數的十等分,1 = 最安全、10 = 最危險)")
c1 = []
for Y in OUTER:
    s_in, _ = inner_pool(Y, model_fn)
    cut = np.percentile(s_in, np.arange(10, 100, 10))
    sub = ev.loc[folds[Y][1], ["y", "outcome", "hold_ret"]].copy()
    sub["組"] = np.searchsorted(cut, scores[(0, Y)], side="right") + 1
    sub["Y"] = Y
    c1.append(sub)
c1 = pd.concat(c1)
c1["y"] = c1["y"].astype(int)
assert c1["hold_ret"].notna().mean() > 0.99, "持有報酬缺太多"


def c1_row(g):
    o = g["outcome"].astype(str)
    return pd.Series({"事件數": len(g), "反轉": g["y"].mean(), "先跌10%": (o == "fell_first").mean(),
                      "先漲10%": (o == "rose_first").mean(), "都沒碰到": o.str.startswith("neither").mean(),
                      "抱20天平均": g["hold_ret"].mean(), "抱20天中位": g["hold_ret"].median(),
                      "抱20天≤−10%": (g["hold_ret"] <= -0.10).mean()})


t_c1 = c1.groupby("組").apply(c1_row, include_groups=False)
t_c1.loc["最高 20%(9–10)"] = c1_row(c1[c1["組"] >= 9])
t_c1.loc["最低 20%(1–2)"] = c1_row(c1[c1["組"] <= 2])
t_c1.loc["全部"] = c1_row(c1)
print(t_c1.round(3).to_string())
print("  逐年(最高 20% vs 最低 20% vs 全部):")
for Y, g in c1.groupby("Y"):
    hi, lo, al = c1_row(g[g["組"] >= 9]), c1_row(g[g["組"] <= 2]), c1_row(g)
    print(f"  {Y}  先跌10% {hi['先跌10%']:.3f}/{lo['先跌10%']:.3f}/{al['先跌10%']:.3f}   "
          f"抱20天平均 {hi['抱20天平均']:+.4f}/{lo['抱20天平均']:+.4f}/{al['抱20天平均']:+.4f}   "
          f"事件數 {int(hi['事件數'])}/{int(lo['事件數'])}/{int(al['事件數'])}")


# ---------------------------------------------------------------- S4 多兩個驗證年(附報)
extra = [X for X in (2019, 2020) if X in YEARS]
if extra:
    print("\n## S4 多兩個驗證年(附報,不判定;AUROC 區間 = 整天重抽 1000 次,差的區間 = 每 20 個交易日一塊)")
    for X in extra:
        tr, va = folds[X]
        y, dates, blk = yv(X), ev.loc[va, "date"].to_numpy(), blk_of(X)
        sA, sD = scores[(0, X)], drop_scores(X)
        sT = fit_score(FROZEN, ev[tr], ev[va], cols=TECH)
        lo_a, hi_a = bootstrap_ci(y, sA, dates, n_boot=N_BOOT, seed=0)
        lo_d, hi_d = bootstrap_ci(y, sD, dates, n_boot=N_BOOT, seed=0)
        dd, lo, hi = boot(y, sD, sA, blk)
        dm, lm, hm = boot(y, sT, sA, blk)
        print(f"  {X}(訓練 {int(tr.sum()):,} / 驗證 {int(va.sum()):,},反轉 {y.mean():.1%})  "
              f"凍結 {auc(y, sA):.3f} [{lo_a:.3f}, {hi_a:.3f}]  跌幅規則 {auc(y, sD):.3f} [{lo_d:.3f}, {hi_d:.3f}]  "
              f"差 {dd:+.3f} [{lo:+.3f}, {hi:+.3f}]  |  技術 56 {auc(y, sT):.3f} → 66 差 {dm:+.3f} [{lm:+.3f}, {hm:+.3f}]")


# ---------------------------------------------------------------- 附註 2:顯著性(不重新訓練,用凍結參數的樣本外分數)
# 這一段在 notes 的 s_sig.py(讀存下的分數)和 repo 的 settings_check.py(剛訓練的分數)逐字相同,兩邊數字要一樣。
def boot_ci(groups, n, fn, seed=0):
    """每 20 個交易日一塊重抽:fn(列號) 回傳一串統計量;回傳點估計、2.5 和 97.5 百分位。"""
    rng = np.random.default_rng(seed)
    point = np.asarray(fn(np.arange(n)), dtype=float)
    draws = np.full((N_BOOT, point.size), np.nan)
    for i in range(N_BOOT):
        ii = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        draws[i] = fn(ii)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi


def block_groups(blk):
    return [np.flatnonzero(blk == k) for k in np.unique(blk)]


def sig(lo, hi):
    return "顯著" if lo > 0 or hi < 0 else "不顯著"


rows_sig = []
for Y in OUTER:
    s_in, y_in = inner_pool(Y, model_fn)
    sub = ev.loc[folds[Y][1], ["y", "outcome", "hold_ret", "block"]].copy()
    sub["score"] = scores[(0, Y)]
    sub["grp"] = np.searchsorted(np.percentile(s_in, np.arange(10, 100, 10)), sub["score"].to_numpy(), side="right") + 1
    sub["pred"] = (sub["score"].to_numpy() >= thresholds(s_in, y_in)["T1 平衡正確率"]).astype(int)
    sub["Y"] = Y
    rows_sig.append(sub)
P = pd.concat(rows_sig, ignore_index=True)
yy, grp, pred = P["y"].astype(int).to_numpy(), P["grp"].to_numpy(), P["pred"].to_numpy()
fell = (P["outcome"].astype(str) == "fell_first").to_numpy(float)
hold = P["hold_ret"].to_numpy(float)
top, bot = grp >= 9, grp <= 2
if MODE == "confirm":
    assert list(np.bincount(grp, minlength=11)[1:]) == [695, 979, 1152, 1315, 1166, 1072, 937, 883, 613, 432], \
        "十等分跟正式跑對不上(先停)"


def c1_fn(ii):
    t, b = ii[top[ii]], ii[bot[ii]]
    return [fell[t].mean() - fell[b].mean(), hold[t].mean() - hold[b].mean(), yy[t].mean() - yy[b].mean(),
            fell[t].mean() - fell[ii].mean(), hold[t].mean() - hold[ii].mean(),
            fell[b].mean() - fell[ii].mean(), hold[b].mean() - hold[ii].mean()]


def s3_fn(ii):
    return [matthews_corrcoef(yy[ii], pred[ii]), balanced_accuracy_score(yy[ii], pred[ii]) - 0.5]


def pp(v, lo, hi):          # 比例、報酬:百分點
    return f"{100 * v:+.1f} 個百分點 [{100 * lo:+.1f}, {100 * hi:+.1f}] {sig(lo, hi)}"


print(f"\n## 附註 2:顯著性(每 20 個交易日一塊重抽 {N_BOOT} 次,95% 區間不含 0 才叫顯著;{NY}合計時各年的區塊一起抽)")
v, lo, hi = boot_ci(block_groups(P["block"].to_numpy()), len(P), c1_fn)
print(f"### 1. 十等分:最危險兩組(9–10,{int(top.sum()):,} 個)對最安全兩組(1–2,{int(bot.sum()):,} 個),{NY}合計")
for i, name in enumerate(["先跌 10% 的比例差", "抱 20 天平均報酬差", "反轉比例差(附)",
                          "最危險兩組 − 全部:先跌 10%", "最危險兩組 − 全部:抱 20 天",
                          "最安全兩組 − 全部:先跌 10%", "最安全兩組 − 全部:抱 20 天"]):
    print(f"  {name:<18s} {pp(v[i], lo[i], hi[i])}")
print("  逐年(附報):最危險兩組 − 最安全兩組")
for Y in OUTER:
    m = (P["Y"] == Y).to_numpy()
    idx = np.flatnonzero(m)
    sub_groups = [g for g in (np.flatnonzero(P["block"].to_numpy()[idx] == k) for k in np.unique(P["block"].to_numpy()[idx]))]
    vy, ly, hy = boot_ci(sub_groups, len(idx), lambda ii, idx=idx: c1_fn(idx[ii])[:2])
    print(f"  {Y}  先跌 10% {pp(vy[0], ly[0], hy[0])}   抱 20 天 {pp(vy[1], ly[1], hy[1])}"
          f"   (最危險 {int(top[idx].sum())} 個、最安全 {int(bot[idx].sum())} 個)")

print(f"### 2. 分類(T1 平衡正確率門檻),{NY}合計")
v, lo, hi = boot_ci(block_groups(P["block"].to_numpy()), len(P), s3_fn)
print(f"  MCC                {v[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] {sig(lo[0], hi[0])}(全部猜反轉是 0)")
print(f"  平衡正確率 − 0.5    {v[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] {sig(lo[1], hi[1])}")
for Y in OUTER:
    m = np.flatnonzero((P["Y"] == Y).to_numpy())
    gy = [np.flatnonzero(P["block"].to_numpy()[m] == k) for k in np.unique(P["block"].to_numpy()[m])]
    vy, ly, hy = boot_ci(gy, len(m), lambda ii, m=m: s3_fn(m[ii]))
    print(f"  {Y}(附報)  MCC {vy[0]:.3f} [{ly[0]:.3f}, {hy[0]:.3f}] {sig(ly[0], hy[0])}   "
          f"平衡正確率 − 0.5 {vy[1]:+.3f} [{ly[1]:+.3f}, {hy[1]:+.3f}]")

print("### 3. 開發期 AUROC:主模型 − 跌幅規則(方向在各年那一折的訓練期決定)")
per_b, dif_b = [], []
for Y in OUTER:
    y, a, b, blk = yv(Y), drop_scores(Y), scores[(0, Y)], blk_of(Y)
    dd, l2, h2 = boot(y, a, b, blk)
    per_b.append((y, a, b, blk))
    dif_b.append(dd)
    print(f"  {Y}  主模型 {auc(y, b):.3f}  跌幅規則 {auc(y, a):.3f}  差 {dd:+.3f} [{l2:+.3f}, {h2:+.3f}] {sig(l2, h2)}")
(_, _), (l95, h95) = mean_ci(per_b)
print(f"  {NY}平均差 {np.mean(dif_b):+.3f} [{l95:+.3f}, {h95:+.3f}] {sig(l95, h95)}")
