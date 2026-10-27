"""韓股 × 論文任務設定:我們的模型 vs Kang (2025)。結果和凍結規格見 docs/KR_SOTA_COMPARISON.md。

    pip install -e ".[models]"
    python notebooks/danny/kr_vs_sota.py --small 150   # 只取 150 檔試跑流程,數字不算
    python notebooks/danny/kr_vs_sota.py               # 全部,約 40 分鐘
    python notebooks/danny/kr_vs_sota_direction.py     # 拆開看分數從哪裡來(讀這支存的機率)

韓股資料包見 docs/KR_DATA.md(KRDATA_HOME 可以換位置)。輸出在 data/kr_vs_sota/(不進 git):
results.json、各組的機率、特徵快取(約 3 GB,跑完可以刪)。
🔴 韓股測試期 2026-10-27 已經跑過一次。這支只是重現;改了特徵或模型再跑,數字要註明「測試期已經看過」。
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score

from krdata import load_kr_prices
from krdata.share import fingerprint
from margin_and_mars import SEEDS, TECH, lightgbm
from twrisk.evaluate import auroc, bootstrap_ci, macro_auroc
from twrisk.features import PAPER_FEATURES, paper_features, technical_features
from twrisk.labels import KANG_KIM, make_labels

OUT = Path(__file__).resolve().parents[2] / "data" / "kr_vs_sota"
PAPER = {"LSTM": (0.6249, 0.4312, 0.4328), "XGBoost": (0.6247, 0.4316, 0.4311), "Dummy": (0.5, 0.1852, 0.3539)}
LABELS = {"A 論文寫法(盤中高低、29 交易日)": KANG_KIM,
          "B 收盤價、20 交易日": replace(KANG_KIM, touch="close", horizon=20)}
CLASSES = ("停利", "停損", "時間到")
TRAIN_END, VAL_END, TEST_END = pd.Timestamp("2020-03-31"), pd.Timestamp("2022-09-29"), pd.Timestamp("2024-12-31")
START, WINDOW = pd.Timestamp("2006-01-02"), 100


def big(seed):
    return LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=1000,
                          subsample=0.5, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                          random_state=seed, verbose=-1)


ARMS = {"我們的模型(凍結版,56 個)": (lightgbm, TECH),
        "放大版(65 個)": (big, TECH + list(PAPER_FEATURES))}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def features(px, cache: Path | None):
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    f = technical_features(px).merge(paper_features(px), on=["code", "date"], how="left")
    f = f[f["date"].between(START, TEST_END)]
    cols = [c for c in f.columns if c not in ("code", "date")]
    f[cols] = f[cols].astype("float32")
    f = f.reset_index(drop=True)
    if cache is not None:
        f.to_parquet(cache)
    return f


def sample(px, rule):
    lab = make_labels(px, rule, include_holdout=True)
    lab = lab[lab["date"] >= START]
    lab = lab.assign(pos=lab.groupby("code").cumcount())
    lab = lab[(lab["date"] <= TEST_END) & lab["y"].notna() & (lab["pos"] >= WINDOW - 1)]
    return lab.drop(columns="pos").reset_index(drop=True)


def metrics(y, p, prev_test):
    per = [auroc((y == k).astype(int), p[:, k]) for k in range(3)]
    pred = p.argmax(1)
    hard = [auroc((y == k).astype(int), (pred == k).astype(float)) for k in range(3)]   # 診斷:用猜的類別、不用機率
    return {"macro_auc": float(np.mean(per)), "weighted_auc": float(np.dot(prev_test, per)),
            "auc_per_class": per, "macro_auc_hard": float(np.mean(hard)), "acc": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"), "f1_weighted": f1_score(y, pred, average="weighted"),
            "pred_share": np.bincount(pred, minlength=3) / len(pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    fp = fingerprint()
    log(f"資料指紋 {fp}")
    px = load_kr_prices(start="2000-01-01", end="2025-03-31")
    if a.small:
        keep = pd.Series(px["code"].unique()).sample(a.small, random_state=0)
        px = px[px["code"].isin(keep)].reset_index(drop=True)
    log(f"價格 {len(px):,} 列、{px['code'].nunique():,} 檔(段)")
    OUT.mkdir(parents=True, exist_ok=True)
    cache = None if a.small else OUT / "_cache_features.parquet"
    feats = features(px, cache)
    log(f"特徵 {len(feats):,} 列 × {feats.shape[1] - 2} 欄")

    results = {}
    for lname, rule in LABELS.items():
        lab = sample(px, rule)
        d = lab.merge(feats, on=["code", "date"], how="left", validate="one_to_one")
        y = d["y"].astype(int).to_numpy()
        dt = d["date"]
        tr = (dt <= TRAIN_END) & (d["label_end"] <= TRAIN_END)
        va = (dt > TRAIN_END) & (dt <= VAL_END)
        te = (dt > VAL_END) & (dt <= TEST_END)
        tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
        share = lambda m: np.bincount(y[m], minlength=3) / m.sum()
        log(f"\n=== {lname}:樣本 {len(d):,}(訓練 {tr.sum():,} / 驗證 {va.sum():,} / 測試 {te.sum():,})")
        for nm, m in (("全部", np.ones(len(y), bool)), ("訓練", tr), ("驗證", va), ("測試", te)):
            log(f"  {nm} 比例 " + "  ".join(f"{c} {s:.1%}" for c, s in zip(CLASSES, share(m))))
        res = {"n": int(len(d)), "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
               "share_all": share(np.ones(len(y), bool)).tolist(), "share_test": share(te).tolist(), "arms": {}}
        major = int(np.bincount(y[tr]).argmax())
        for split, m in (("val", va), ("test", te)):
            pred = np.full(m.sum(), major)
            res["arms"].setdefault("猜多數類", {})[split] = {
                "macro_auc": 0.5, "weighted_auc": 0.5, "acc": accuracy_score(y[m], pred),
                "f1_macro": f1_score(y[m], pred, average="macro"), "f1_weighted": f1_score(y[m], pred, average="weighted")}
        x_tr = d.loc[tr, "atr_14"].to_numpy(float)
        sign = [1.0 if auroc((y[tr] == k).astype(int), np.nan_to_num(x_tr, nan=np.nanmedian(x_tr))) >= 0.5 else -1.0
                for k in range(3)]
        for split, m in (("val", va), ("test", te)):
            x = d.loc[m, "atr_14"].to_numpy(float)
            x = np.nan_to_num(x, nan=np.nanmedian(x_tr))
            p = np.column_stack([s * x for s in sign])
            per = [auroc((y[m] == k).astype(int), p[:, k]) for k in range(3)]
            res["arms"].setdefault("只用 atr_14", {})[split] = {
                "macro_auc": float(np.mean(per)), "weighted_auc": float(np.dot(share(m), per)), "auc_per_class": per}

        for aname, (make, cols) in ARMS.items():
            t0 = time.time()
            models = [make(s).fit(d.loc[tr, cols], y[tr]) for s in SEEDS]
            assert list(models[0].classes_) == [0, 1, 2]
            log(f"  {aname}:訓練 {time.time() - t0:.0f} 秒")
            arm = {}
            for split, m in (("val", va), ("test", te)):
                p = np.mean([mm.predict_proba(d.loc[m, cols]) for mm in models], axis=0)
                arm[split] = metrics(y[m], p, share(m))
                if split == "test" and a.n_boot:
                    arm[split]["macro_auc_ci"] = bootstrap_ci(y[m], p, dt[m].to_numpy(), a.n_boot, 0)
                np.save(OUT / f"_proba_{list(LABELS).index(lname)}_{list(ARMS).index(aname)}_{split}.npy",
                        p.astype("float32")) if not a.small else None
            res["arms"][aname] = arm
            for split in ("val", "test"):
                r = arm[split]
                ci = r.get("macro_auc_ci")
                log(f"    {split:4s} macro AUC {r['macro_auc']:.4f}" + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")
                    + f"  weighted {r['weighted_auc']:.4f}  各類 " + "/".join(f"{v:.3f}" for v in r["auc_per_class"])
                    + f"  用猜的類別算 {r['macro_auc_hard']:.4f}  正確率 {r['acc']:.4f}  F1 macro {r['f1_macro']:.4f} weighted {r['f1_weighted']:.4f}"
                    + "  猜的比例 " + "/".join(f"{v:.0%}" for v in r["pred_share"]))
        for nm in ("猜多數類", "只用 atr_14"):
            for split in ("val", "test"):
                r = res["arms"][nm][split]
                log(f"  {nm:10s} {split:4s} macro AUC {r['macro_auc']:.4f}  weighted {r['weighted_auc']:.4f}"
                    + (f"  正確率 {r['acc']:.4f}  F1 macro {r['f1_macro']:.4f} weighted {r['f1_weighted']:.4f}" if "acc" in r else
                       "  各類 " + "/".join(f"{v:.3f}" for v in r["auc_per_class"])))
        results[lname] = res
    if not a.small:
        def conv(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, tuple):
                return list(o)
            raise TypeError(type(o))
        (OUT / "results.json").write_text(json.dumps({"fingerprint": fp, "paper": PAPER, "results": results},
                                                     ensure_ascii=False, indent=1, default=conv), encoding="utf-8")
    log("完成")


if __name__ == "__main__":
    main()
