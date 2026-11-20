"""韓股 × Chung & Kim (2026) 的任務設定:季末觀測、60 個交易日內最大跌幅 > 40%、論文的 10 折往前滾動。
結果與凍結規格見 docs/KR_CHUNG_COMPARISON.md。

    pip install -e ".[models]"
    python notebooks/danny/kr_chung_crash.py --small 300        # 只取 300 檔試流程,數字不算
    python notebooks/danny/kr_chung_crash.py                    # 全部,約 20 分鐘;輸出 data/kr_chung/(不進 git)
    python notebooks/danny/kr_chung_crash.py --vkospi 檔案.csv  # 有 KRX 的 VKOSPI 日線時多跑一組
    python notebooks/danny/kr_chung_crash.py --eval val         # 🟢 開發、調參用這個:在每折的 2 個驗證季末評分(各算再平均)
                                                                # ⚠️ 第 2 個驗證季末 = 前一折的測試季末(同一天、不同模型)

韓股資料包見 docs/KR_DATA.md。模型設定從 model_zoo 拿;LightGBM 凍結版 = 台股最終測試那一組,一個參數不改。
樣本、特徵、折都在 build();要試新做法就 `from kr_chung_crash import build, fold_rows`(例:kr_chung_experiments.py)。
🔴 這個設定的測試季末 2026-10-28 跑過一次。改特徵或模型請用驗證季末(--eval val),不要拿測試季末挑。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from krdata import load_kr_prices, load_kr_table
from krdata.share import fingerprint
from margin_and_mars import TECH, lightgbm
from model_zoo import MODELS, SEEDS, fit_score
from twrisk.evaluate import auroc, average_precision
from twrisk.features import technical_features

OUT = Path(__file__).resolve().parents[2] / "data" / "kr_chung"
HORIZON, THRESHOLD = 60, 0.40                      # 60 個交易日、最大跌幅 40%
FIRST_Q, LAST_TEST_Q = "2015Q1", "2024Q2"          # 論文的範圍
N_TRAIN, N_VAL, N_GAP, STRIDE, N_FOLDS = 16, 2, 1, 2, 10
SIMPLE = ["ret_60", "rvol_60", "mdd_60", "p52w_high", "p52w_low", "is_kosdaq"]
MARKET = ["mkt_ret_60", "mkt_rvol_20"]
VKOSPI = ["vkospi", "vkospi_chg_20"]
PAPER = {"CatBoost 含 VKOSPI + 小波": 0.841, "四種樹平均,不含 VKOSPI:小波": 0.7882, "四種樹平均,不含 VKOSPI:簡單統計": 0.7747}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def quarter_ends(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """KOSPI 日曆上每個日曆季的最後一個交易日。"""
    s = pd.Series(cal)
    return pd.DatetimeIndex(s.groupby(cal.to_period("Q")).max().to_numpy())


def window_mdd(close: np.ndarray, pos: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """論文 eq. 1 的最大跌幅:視窗 [t+lo, t+hi] 內由高點往下的最大跌幅;視窗超出資料是 NaN。pos = 要算的列位置。
    之後 60 天(標籤)用 lo=0, hi=60;過去 60 天(特徵)用 lo=-60, hi=0。"""
    out = np.full(len(pos), np.nan)
    for i, t in enumerate(pos):
        if t + lo >= 0 and t + hi < len(close):
            w = close[t + lo:t + hi + 1]
            peak = np.maximum.accumulate(w)
            out[i] = np.max((peak - w) / peak)
    return out


def simple_stats(px: pd.DataFrame) -> pd.DataFrame:
    """每一列的簡單統計(過去 60 日 MDD 只在觀測日算,見 main)。"""
    g = px.groupby("code", sort=False)
    out = px[["code", "date"]].copy()
    out["ret_60"] = g["adj_close"].pct_change(HORIZON)
    out["rvol_60"] = g["adj_close"].pct_change().groupby(px["code"]).transform(lambda s: s.rolling(HORIZON).std())
    out["p52w_high"] = px["adj_close"] / g["adj_high"].transform(lambda s: s.rolling(250, min_periods=120).max())
    out["p52w_low"] = px["adj_close"] / g["adj_low"].transform(lambda s: s.rolling(250, min_periods=120).min())
    out["is_kosdaq"] = (px["market"] == "KOSDAQ").astype(float)
    out["pos"] = g.cumcount()
    return out


def tech_at(px: pd.DataFrame, dates: pd.DatetimeIndex, chunk: int = 300) -> pd.DataFrame:
    """技術指標只留觀測日那幾列;分批算,筆電也跑得動。"""
    codes = px["code"].unique()
    parts = []
    for i in range(0, len(codes), chunk):
        sub = px[px["code"].isin(codes[i:i + chunk])]
        f = technical_features(sub)
        parts.append(f[f["date"].isin(dates)])
    return pd.concat(parts, ignore_index=True)


def market_feats(idx: pd.DataFrame) -> pd.DataFrame:
    k = idx[idx["code"] == "KOSPI"].sort_values("date")[["date", "close"]].copy()
    k["mkt_ret_60"] = k["close"].pct_change(HORIZON)
    k["mkt_rvol_20"] = k["close"].pct_change().rolling(20).std()
    return k[["date", *MARKET]]


def load_vkospi(path: Path, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """KRX 匯出的 VKOSPI 日線 CSV(欄名找「일자 / date」與「종가 / close」),對齊 KOSPI 日曆算 20 日變化。"""
    for enc in ("utf-8-sig", "cp949"):
        try:
            raw = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    dcol = next(c for c in raw.columns if str(c).strip().lower() in ("일자", "date", "날짜"))
    ccol = next(c for c in raw.columns if str(c).strip().lower() in ("종가", "close", "지수"))
    v = pd.DataFrame({"date": pd.to_datetime(raw[dcol].astype(str).str.replace("/", "-")),
                      "vkospi": pd.to_numeric(raw[ccol].astype(str).str.replace(",", ""), errors="coerce")})
    v = v.dropna().sort_values("date").drop_duplicates("date")
    v = v.set_index("date").reindex(cal).ffill().reset_index().rename(columns={"index": "date"})
    v["vkospi_chg_20"] = v["vkospi"] / v["vkospi"].shift(20) - 1
    return v


def lift_at(y, s, frac=0.10):
    top = s >= np.quantile(s, 1 - frac)
    return float(y[top].mean() / y.mean()) if y.mean() > 0 else np.nan


def recall_at_fpr(y, s, fpr=0.10):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def fold_metrics(y, s, dates=None):
    """一折的指標。評分段有好幾個季末(驗證 2 季)時每個季末各算再平均 —— 只比同一天的股票,跟測試季末一樣。"""
    if dates is not None and len(np.unique(dates)) > 1:
        parts = [fold_metrics(y[dates == t], s[dates == t]) for t in np.unique(dates)]
        return {"n": int(len(y)), "crash_rate": float(y.mean()),
                **{k: float(np.mean([p[k] for p in parts])) for k in ("auc", "pr_auc", "lift10", "recall_fpr10")}}
    return {"n": int(len(y)), "crash_rate": float(y.mean()), "auc": auroc(y, s), "pr_auc": average_precision(y, s),
            "lift10": lift_at(y, s), "recall_fpr10": recall_at_fpr(y, s)}


def fold_rows(d: pd.DataFrame, f: dict, part: str) -> pd.DataFrame:
    """一折的訓練(train)/ 驗證(val)/ 測試(test)列。"""
    if part == "test":
        return d[d["qi"] == f["test"]]
    lo, hi = f[part]
    return d[(d["qi"] >= lo) & (d["qi"] <= hi)]


def build(small: int = 0, vkospi: Path | None = None):
    """樣本、特徵、論文的 10 折。回傳 (d, folds, arms, fp)。d 每列 = 季末 × 股票:
    y = 之後 60 天 MDD > 40%(論文的標籤);y_mkt = 扣掉大盤的版本(股價 ÷ 所屬板的指數,再算同樣的 MDD > 40%)。"""
    fp = fingerprint()
    log(f"資料指紋 {fp}")
    idx = load_kr_table("index")
    cal = pd.DatetimeIndex(np.sort(idx.loc[idx["code"] == "KOSPI", "date"].unique()))
    q = quarter_ends(cal)
    q = q[(q.to_period("Q") >= FIRST_Q) & (q.to_period("Q") <= LAST_TEST_Q)]
    assert len(q) == 38, len(q)
    px = load_kr_prices(start="2013-06-01", end="2024-12-31")
    if small:
        keep = pd.Series(px["code"].unique()).sample(small, random_state=0)
        px = px[px["code"].isin(keep)].reset_index(drop=True)
    px = px.sort_values(["code", "date"]).reset_index(drop=True)
    log(f"價格 {len(px):,} 列、{px['code'].nunique():,} 檔;季末觀測日 {len(q)} 天 {q[0].date()} ~ {q[-1].date()}")

    # ---- 樣本:季末 ×(股票),標籤 = 之後 60 個交易日的 MDD > 40%
    simple = simple_stats(px)
    obs = simple[simple["date"].isin(q)].copy()
    close = px["adj_close"].to_numpy(float)
    ix = idx.pivot(index="date", columns="code", values="close").sort_index().ffill().reindex(px["date"].to_numpy())
    rel = close / np.where(px["market"].to_numpy() == "KOSDAQ", ix["KOSDAQ"].to_numpy(), ix["KOSPI"].to_numpy())
    starts = px.groupby("code", sort=False).indices
    fwd, past, fwd_rel = (np.full(len(obs), np.nan) for _ in range(3))
    for code, rows in obs.groupby("code", sort=False).indices.items():
        ci, pos = starts[code], obs["pos"].to_numpy()[rows]
        fwd[rows] = window_mdd(close[ci], pos, 0, HORIZON)
        past[rows] = window_mdd(close[ci], pos, -HORIZON, 0)
        fwd_rel[rows] = window_mdd(rel[ci], pos, 0, HORIZON)
    obs["fwd_mdd"], obs["mdd_60"], obs["fwd_mdd_mkt"] = fwd, past, fwd_rel
    obs = obs[(obs["pos"] >= HORIZON) & (obs["rvol_60"] > 0) & obs["fwd_mdd"].notna()].copy()
    assert obs["fwd_mdd_mkt"].notna().all(), "指數有缺日"
    obs["y"] = (obs["fwd_mdd"] > THRESHOLD).astype(int)
    obs["y_mkt"] = (obs["fwd_mdd_mkt"] > THRESHOLD).astype(int)
    log(f"樣本 {len(obs):,} 筆,崩跌 {obs['y'].mean():.2%}(扣掉大盤的版本 {obs['y_mkt'].mean():.2%})")

    # ---- 特徵
    t0 = time.time()
    feats = tech_at(px, q)
    log(f"技術指標 {len(feats):,} 列 × {feats.shape[1] - 2} 欄,{time.time() - t0:.0f} 秒")
    d = obs.merge(feats, on=["code", "date"], how="left", validate="one_to_one").merge(market_feats(idx), on="date", how="left")
    arms = {"我們的模型(技術指標 56)": TECH, "簡單統計 6": SIMPLE, "全部(技術指標 + 簡單統計 + 市場波動)": TECH + SIMPLE + MARKET}
    if vkospi is not None:
        d = d.merge(load_vkospi(vkospi, cal), on="date", how="left")
        assert d["vkospi"].notna().all(), "VKOSPI 有缺"
        arms["技術指標 + VKOSPI"] = TECH + VKOSPI
        arms["全部 + VKOSPI"] = TECH + SIMPLE + MARKET + VKOSPI
    qi = {dt: i for i, dt in enumerate(q)}
    d["qi"] = d["date"].map(qi)

    # ---- 論文的 10 折:訓練 16 季、驗證 2 季、空 1 季、測試 1 季,每折往前 2 季
    folds = []
    for k in range(N_FOLDS):
        t = N_TRAIN + N_VAL + N_GAP + STRIDE * k
        folds.append({"train": (t - N_GAP - N_VAL - N_TRAIN, t - N_GAP - N_VAL - 1), "val": (t - N_GAP - N_VAL, t - N_GAP - 1),
                      "test": t, "test_date": str(q[t].date())})
    assert folds[0]["test_date"] == "2019-12-30" and folds[-1]["test_date"] == "2024-06-28", folds
    return d, folds, arms, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", type=int, default=0)
    ap.add_argument("--vkospi", type=Path, default=None)
    ap.add_argument("--eval", choices=("test", "val"), default="test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d, folds, arms, fp = build(a.small, a.vkospi)
    results = {"fingerprint": fp, "paper": PAPER, "folds": folds, "eval": a.eval, "arms": {}}
    tag = "" if a.eval == "test" else "_val"

    def split(f):
        return fold_rows(d, f, "train"), fold_rows(d, f, a.eval)

    def run(name, cols, make=lightgbm, seeds=SEEDS):
        rows = []
        for f in folds:
            tr, te = split(f)
            s = fit_score(make, seeds, tr, te, cols)
            if not a.small:
                np.save(OUT / f"score{tag}_{name}_{f['test_date']}.npy", s.astype("float32"))
            rows.append({"test_date": f["test_date"], "n_train": int(len(tr)),
                         **fold_metrics(te["y"].to_numpy(), s, te["date"].to_numpy())})
        auc = np.array([r["auc"] for r in rows])
        results["arms"][name] = {"folds": rows, "auc_mean": float(auc.mean()), "auc_std": float(auc.std(ddof=1)),
                                 "auc_mean_ex0": float(auc[1:].mean()),
                                 "pr_auc_mean": float(np.mean([r["pr_auc"] for r in rows])),
                                 "lift10_mean": float(np.mean([r["lift10"] for r in rows])),
                                 "recall_fpr10_mean": float(np.mean([r["recall_fpr10"] for r in rows]))}
        r = results["arms"][name]
        log(f"  {name}: AUC {r['auc_mean']:.3f} ± {r['auc_std']:.3f}(去掉第 0 折 {r['auc_mean_ex0']:.3f})  PR-AUC {r['pr_auc_mean']:.3f}  "
            f"Lift@10% {r['lift10_mean']:.2f}  Recall@FPR10% {r['recall_fpr10_mean']:.3f}")
        log("    各折 AUC " + " ".join(f"{x:.3f}" for x in auc))

    log(f"\n## 每折的樣本(評分段 = {'測試季末' if a.eval == 'test' else '驗證季末 2 季'})")
    for k, f in enumerate(folds):
        tr, te = split(f)
        log(f"  折 {k}(測試 {f['test_date']}):評分 {len(te):,} 筆,崩跌 {te['y'].mean():.1%};訓練 {len(tr):,} 筆,崩跌 {tr['y'].mean():.1%}")

    log("\n## 基準線")
    rows = []
    for f in folds:
        tr, te = split(f)
        sign = 1.0 if auroc(tr["y"], tr["rvol_60"]) >= 0.5 else -1.0
        rows.append({"test_date": f["test_date"],
                     **fold_metrics(te["y"].to_numpy(), sign * te["rvol_60"].to_numpy(), te["date"].to_numpy())})
    auc = np.array([r["auc"] for r in rows])
    results["arms"]["只用 rvol_60"] = {"folds": rows, "auc_mean": float(auc.mean()), "auc_std": float(auc.std(ddof=1)),
                                      "auc_mean_ex0": float(auc[1:].mean())}
    log(f"  只用 60 日報酬標準差:AUC {auc.mean():.3f} ± {auc.std(ddof=1):.3f}(去掉第 0 折 {auc[1:].mean():.3f})")
    log("    各折 AUC " + " ".join(f"{x:.3f}" for x in auc))
    log(f"  猜多數類(全部猜不崩):AUC 0.500,正確率 = 1 − 崩跌比例")

    log("\n## 我們的模型(LightGBM 凍結版)換特徵")
    for name, cols in arms.items():
        run(name, cols)

    log("\n## 模型比較(技術指標 56 個)")
    for name, (make, seeds) in MODELS.items():
        if name == "LightGBM":
            continue
        run(f"{name}(技術指標 56)", TECH, make, seeds)

    if not a.small:
        d[["code", "date", "qi", "y", "fwd_mdd", "y_mkt", "fwd_mdd_mkt"]].to_parquet(OUT / "sample.parquet", index=False)
        (OUT / f"results{tag}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("完成")


if __name__ == "__main__":
    main()
