"""新特徵有沒有幫助?一個指令,跟凍結的模型比(只用開發期 2016–2023)。

    pip install -e ".[models]"
    python notebooks/danny/try_features.py twrisk.features:candle_features              # 共用區的特徵函式
    python notebooks/danny/try_features.py notebooks/brian/my_features.py:path_features  # 自己檔案裡的函式
    python notebooks/danny/try_features.py my_features.parquet                          # 已經算好的表

新特徵可以是:
  - 一個函式:吃 `load_prices(adjust=True, with_margin=True)` 的輸出(全市場),回傳 code、date + 特徵欄的 DataFrame。
    一個 (code, date) 一列,`date` 那一列只能用到那天收盤(含當天盤後公布的資料)為止。
  - 一個 .parquet / .csv 檔:欄位 code、date + 特徵欄,意思同上。
  只想試其中幾欄:加 `--cols 欄1,欄2`。

比三組(同一批事件、凍結的 LightGBM,設定見 docs/FINAL_TEST.md):
  A  66 個(技術指標 56 + 融資融券 10)= 最終測試凍結的模型
  B  66 個 + 新特徵
  P  66 個 + 新特徵,但每一欄在事件之間打亂(訓練段種子 0、驗證段種子 1)—— 看「多幾欄」本身會讓 AUROC 動多少
開發期 walk_forward 三輪(驗證 2021、2022、2023)。AUROC 和差距都附「整天重抽 500 次」的 95% 區間。

三條都過才算有幫助(先講好的規則,跟 K 線型態那次一樣,見 docs/FEATURES.md):
  1. 三年的 B − A 都 > 0
  2. 至少兩年的 B − A 區間整個在 0 以上
  3. 三年平均的 B − A > 三年平均的 P − A

🔴 只看開發期。測試期 2024–2026 只拿來評估,這支不會跑;不論結果,最終測試凍結的 66 個不改。
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from margin_and_mars import MARGIN, TECH, Ensemble, day_bootstrap_diff, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc, bootstrap_ci
from twrisk.features import margin_features, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import walk_forward

BASE = TECH + MARGIN                     # 最終測試凍結的 66 個
N_BOOT = 500
KEYS = ["code", "date"]
RESERVED = {"y", "outcome", "hit_day", "label_end"}                 # 標籤的欄位
RULES = ("三年的 B-A 都 > 0", "至少兩年的 B-A 區間整個在 0 以上", "三年平均的 B-A > 三年平均的 P-A")


# ---------------------------------------------------------------- 讀新特徵
def load_source(source: str, px: pd.DataFrame) -> pd.DataFrame:
    """'模組:函式'、'檔案.py:函式' → 呼叫函式(傳入 px);'檔案.parquet' / '檔案.csv' → 讀檔。"""
    path = Path(source)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={"code": str})
    target, sep, func = source.rpartition(":")
    if not sep or not target or not func:
        raise ValueError(f"看不懂 {source!r}:要寫成 '模組:函式'、'檔案.py:函式',或 .parquet / .csv 檔")
    if target.lower().endswith(".py"):
        file = Path(target).resolve()
        if not file.exists():
            raise FileNotFoundError(f"找不到 {file}")
        spec = importlib.util.spec_from_file_location(file.stem, file)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(file.parent))           # 讓那個檔案能 import 同一個資料夾裡的東西
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if not hasattr(module, func):
        raise AttributeError(f"{target} 裡沒有 {func}")
    out = getattr(module, func)(px)
    if not isinstance(out, pd.DataFrame):
        raise TypeError(f"{func}(px) 要回傳 DataFrame,拿到的是 {type(out).__name__}")
    return out


def check_new(table: pd.DataFrame, cols=None, date_dtype=None) -> tuple[pd.DataFrame, list[str]]:
    """檢查新特徵表,回傳 (整理好的表, 新特徵欄位)。常見的錯在這裡就擋下來,不要跑完才發現。"""
    missing = [k for k in KEYS if k not in table.columns]
    if missing:
        raise KeyError(f"新特徵表少了 {missing} 欄;要有 code、date 跟特徵欄")
    cols = [c for c in table.columns if c not in KEYS] if cols is None else list(cols)
    if not cols:
        raise ValueError("新特徵表除了 code、date 之外沒有別的欄位")
    absent = [c for c in cols if c not in table.columns]
    if absent:
        raise KeyError(f"新特徵表裡沒有 {absent}")
    clash = [c for c in cols if c in set(BASE) | RESERVED]
    if clash:
        raise ValueError(f"{clash} 跟凍結的 66 個或標籤欄位同名,請改名(不然比的就不是「多了新特徵」)")
    t = table[KEYS + cols].copy()
    t["code"] = t["code"].astype(str).str.strip()
    t["date"] = pd.to_datetime(t["date"])
    if date_dtype is not None:
        t["date"] = t["date"].astype(date_dtype)
    dup = t.duplicated(KEYS)
    if dup.any():
        raise ValueError(f"有 {int(dup.sum())} 個 (code, date) 重複出現;一個 (code, date) 只能有一列")
    for c in cols:
        if pd.api.types.is_bool_dtype(t[c]):
            t[c] = t[c].astype(float)
        if not pd.api.types.is_numeric_dtype(t[c]):
            raise TypeError(f"{c} 不是數字欄({t[c].dtype});類別請先轉成 0/1 或代碼")
        t[c] = pd.to_numeric(t[c]).astype(float)
    return t, cols


# ---------------------------------------------------------------- 資料
def build_data(px: pd.DataFrame, new: pd.DataFrame | None = None, tech: pd.DataFrame | None = None) -> pd.DataFrame:
    """事件 + 主標籤 + 凍結的 66 個(+ 新特徵),2024 年以後的標籤是遮掉的。
    tech = 已經算好的 technical_features(px)(可省略,省略就現算)。"""
    ev = find_events(px)
    tech = technical_features(px) if tech is None else tech
    data = (make_labels(px, MAIN, at=ev)
            .merge(tech, on=KEYS, how="left")
            .merge(margin_features(px), on=KEYS, how="left"))
    if new is not None:
        data = data.merge(new, on=KEYS, how="left", validate="one_to_one")
    return data


def coverage(data: pd.DataFrame, cols) -> pd.DataFrame:
    """開發期事件上,每個新特徵有值的比例、有幾種不同的值。"""
    dev = data[data["y"].notna()]
    return pd.DataFrame({"有值": dev[cols].notna().mean(), "不同的值": dev[cols].nunique()})


# ---------------------------------------------------------------- 比較
def shuffled(df: pd.DataFrame, cols, seed: int) -> pd.DataFrame:
    """對照組:新特徵各欄在事件之間各自打亂 —— 每一欄的分布不變,跟標籤的關係沒了。"""
    out, rng = df.copy(), np.random.default_rng(seed)
    for c in cols:
        out[c] = out[c].to_numpy()[rng.permutation(len(out))]
    return out


def compare(data: pd.DataFrame, new_cols, base=BASE, n_boot: int = N_BOOT) -> dict:
    """A(base)、B(base + 新特徵)、P(base + 打亂的新特徵),開發期三輪的 AUROC 與差距。"""
    base, new_cols = list(base), list(new_cols)
    years = []
    for name, tr, va in walk_forward(data):
        train, valid = data[tr], data[va]
        y, dates = valid["y"].astype(int).to_numpy(), valid["date"].to_numpy()
        a = Ensemble(lightgbm, base).fit(train).score(valid)
        b = Ensemble(lightgbm, base + new_cols).fit(train).score(valid)
        p = (Ensemble(lightgbm, base + new_cols).fit(shuffled(train, new_cols, 0))
             .score(shuffled(valid, new_cols, 1)))
        row = {"year": int(name[-4:]), "n_train": int(tr.sum()), "n_valid": int(va.sum())}
        for arm, s in (("A", a), ("B", b), ("P", p)):
            row[arm] = (auroc(y, s), *bootstrap_ci(y, s, dates, n_boot=n_boot, seed=0))
        row["B-A"] = day_bootstrap_diff(y, a, b, dates, n_boot=n_boot)
        row["P-A"] = day_bootstrap_diff(y, a, p, dates, n_boot=n_boot)
        years.append(row)
    mean_b = float(np.mean([r["B-A"][0] for r in years]))
    mean_p = float(np.mean([r["P-A"][0] for r in years]))
    checks = [all(r["B-A"][0] > 0 for r in years),
              sum(r["B-A"][1] > 0 for r in years) >= 2,
              mean_b > mean_p]
    return {"years": years, "mean_b": mean_b, "mean_p": mean_p, "checks": checks, "helps": all(checks),
            "base": base, "new": new_cols, "n_boot": n_boot}


def report(res: dict) -> str:
    def ci(t):
        return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"

    def dci(t):
        return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"

    k, n = len(res["base"]), len(res["new"])
    lines = [f"## 開發期 AUROC(95% 區間:整天重抽 {res['n_boot']} 次)",
             f"  A = {k} 個(凍結的模型)  B = A + 新特徵 {n} 個  P = A + 新特徵 {n} 個但打亂(對照組)",
             "  年份  驗證事件  A                     B                     P"]
    for r in res["years"]:
        lines.append(f"  {r['year']}  {r['n_valid']:>7,}   {ci(r['A'])}  {ci(r['B'])}  {ci(r['P'])}")
    lines += ["", "## 差距(同一批事件、整天重抽的 95% 區間)", "  年份  B-A                        P-A"]
    for r in res["years"]:
        lines.append(f"  {r['year']}  {dci(r['B-A'])}   {dci(r['P-A'])}")
    lines.append(f"  三年平均  B-A {res['mean_b']:+.3f}   P-A {res['mean_p']:+.3f}")
    lines += ["", "## 判讀(三條都過才算有幫助)"]
    lines += [f"  {'✅ 過  ' if ok else '❌ 沒過'}  {name}" for name, ok in zip(RULES, res["checks"])]
    lines.append(f"  → {'有幫助' if res['helps'] else '沒有幫助'}"
                 "(開發期的結果;要不要加進主模型、要不要跑測試期,全組一起決定)")
    return "\n".join(lines)


# ---------------------------------------------------------------- 指令
def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,✅ 這類符號換成 ?,不會跑完才當掉
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="新特徵加進凍結的 LightGBM(66 個)有沒有幫助 —— 只用開發期")
    ap.add_argument("source", help="'模組:函式'、'檔案.py:函式',或 .parquet / .csv 檔(code、date + 特徵欄)")
    ap.add_argument("--cols", help="只用這幾欄,逗號分開(預設:code、date 以外全部)")
    args = ap.parse_args(argv)

    t0 = time.time()
    px = load_prices(adjust=True, with_margin=True)
    table = load_source(args.source, px)
    pick = [c.strip() for c in args.cols.split(",") if c.strip()] if args.cols else None
    new, cols = check_new(table, pick, date_dtype=px["date"].dtype)
    data = build_data(px, new)
    dev = data[data["y"].notna()]
    print(f"新特徵 {len(cols)} 個:{', '.join(cols)}")
    print(f"開發期事件 {len(dev):,} 個,反轉 {dev['y'].mean():.1%}(資料包 e0d7b104ee98 應該是 21,498 個、53.6%)")
    cov = coverage(data, cols)
    print("\n## 新特徵在開發期事件上的檢查")
    print(cov.to_string(formatters={"有值": "{:.1%}".format}))
    if (cov["有值"] == 0).any():
        raise SystemExit(f"🔴 {list(cov.index[cov['有值'] == 0])} 在事件上全是空值 —— "
                         "通常是 code 或 date 對不上(code 要是文字、date 要是預測日 t+1)")
    for c in cov.index[cov["不同的值"] <= 1]:
        print(f"  ⚠️ {c} 在開發期事件上只有一種值,模型用不到它")

    print()
    print(report(compare(data, cols)))
    print(f"\n(花了 {time.time() - t0:.0f} 秒)")


if __name__ == "__main__":
    main()
