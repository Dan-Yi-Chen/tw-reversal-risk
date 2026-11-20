# Danny 的工作區

## 給組員的起手工具

三樣東西，照著打指令就好，不用自己設計評估流程。先裝一次（要先匯入資料包 `e0d7b104ee98`）：

```bash
pip install -e ".[models]"
```

Mac 上 `import lightgbm` 如果出現 libomp 的錯誤，先跑 `brew install libomp`。

### 1. 新特徵有沒有幫助：`try_features.py`（約 1 分鐘）

```bash
python notebooks/danny/try_features.py twrisk.features:candle_features
```

把 `twrisk.features:candle_features` 換成你的特徵：

| 你的特徵在哪 | 指令裡寫 |
|---|---|
| 共用區 `src/twrisk/features/` 的函式 | `twrisk.features.檔名:函式名` |
| 自己資料夾的 .py | `notebooks/你的名字/檔名.py:函式名` |
| 已經算好存成檔案 | `檔名.parquet` 或 `檔名.csv` |

- 特徵函式吃 `load_prices(adjust=True, with_margin=True)` 的輸出（全市場），回傳 `code`、`date` 加上特徵欄，
  一個 (code, date) 一列。`date` 那一列只能用到那天收盤（含當天盤後公布的資料）為止。
- 只想試其中幾欄：加 `--cols 欄1,欄2`。
- 它會比三組：**A** = 凍結的 66 個（最終測試的模型）、**B** = A + 新特徵、**P** = A + 新特徵但每欄打亂（對照組）。
  開發期三輪（驗證 2021、2022、2023），AUROC 和差距都附「整天重抽 500 次」的區間，最後印三條規則：
  1. 三年的 B − A 都 > 0
  2. 至少兩年的 B − A 區間整個在 0 以上
  3. 三年平均的 B − A > 三年平均的 P − A

  **三條都過才算有幫助。** 把整段輸出貼到 PR 裡。上面那行（K 線型態）跑出來跟 `docs/FEATURES.md` 那張表一模一樣：沒有幫助。

### 2. 主模型的 SHAP：`shap_frozen.py`（約 1 分鐘）

```bash
python notebooks/danny/shap_frozen.py
```

解釋最終測試凍結的模型（開發期三輪，每一輪解釋驗證年的事件）。輸出在 `data/shap_frozen/`：

| 檔案 | 內容 | 拿來做 |
|---|---|---|
| `shap_dev.parquet` | 2021–2023 每個事件一列（9,244 個）：`score`（模型分數）、`y`（1 = 反轉）、分組欄位、66 個特徵值、66 個 SHAP（`shap_特徵名`） | 相依圖、錯誤分析 |
| `importance.csv` | 每個特徵的平均 \|SHAP\|（三年合計、每一年）和每一年的名次 | 前 15 名、三年穩定度 |
| `group_importance.csv` | 日 K、週 K、背離、融資融券各一列（每個事件先把組內 SHAP 加起來，再取平均 \|SHAP\|） | 各組合計 |
| `features.csv` | 每個特徵屬於哪一組、中文名稱、公式 | 圖上的名字 |

分組欄位：`year`；`margin_group`（可以融資／不能融資／沒有資料）；`rise_group`（高點前 5 天漲 15–20%／20–30%／30% 以上，
原始值 `rise_5d`）；`mkt_group`（大盤漲／大盤跌，原始值 `mkt_ret_20` = 當天全市場每檔股票近 20 天報酬的平均）。

```python
import pandas as pd
from twrisk.evaluate import auroc

df = pd.read_parquet("data/shap_frozen/shap_dev.parquet")
for name, g in df.groupby("margin_group"):
    print(name, len(g), f"反轉 {g['y'].mean():.1%}", f"AUROC {auroc(g['y'], g['score']):.3f}")
```

SHAP 的單位是 log-odds：正的 = 把這個事件往「反轉」推，負的 = 往「延續」推。**只拿來解釋，不要回頭改模型或挑特徵。**

### 3. LSTM 的輸入序列：`twrisk.sequences`

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, MAIN
from twrisk.sequences import event_sequences
from twrisk.splits import walk_forward

px = load_prices(adjust=True)
lab = make_labels(px, MAIN, at=find_events(px))
X, info = event_sequences(px, lab)       # X:(事件數, 60, 5),跟 lab 一列對一列
for name, tr, va in walk_forward(lab):
    X_tr, y_tr = X[tr], lab.loc[tr, "y"].astype(int).to_numpy()
    X_va, y_va = X[va], lab.loc[va, "y"].astype(int).to_numpy()
```

- 每個事件取到 t+1（第一根下跌那天）為止的最後 60 個交易日，一天 5 個數字：開、高、低、收、成交金額。
  **不會用到 t+1 之後的資料**：`tests/test_sequences.py` 把 t+1 之後的資料刪掉或改成亂數，結果都一模一樣。
- 價格是 log(那天的價 / t+1 收盤)，成交金額是 log(1 + 金額) 減掉這 60 天的平均。
- 歷史不到 60 天的事件（開發期 670 個）前面是空值，`info["n_days"]` 是有資料的天數；補 0 還是遮罩自己決定。

## 其他實驗

(在這裡寫你目前在做什麼、試過哪些方向、結論是什麼)

- `feature_selection.py`:LightGBM + 特徵篩選(去重複、排列重要性,2021–2022 選、2023 確認)。結果寫在 `docs/FEATURES.md` 最後一段。
- `margin_and_mars.py`:融資融券特徵有沒有用、MARS 式分段直線模型 vs 邏輯迴歸 vs LightGBM。結果寫在 `docs/FEATURES.md` 最後一段。
- `paper_indicators.py`:SOTA 論文的指標(一目均衡表、Stochastic RSI、CMF、120 / 240 天 EMA)加進來有沒有用(只用開發期)。結果寫在 `docs/FEATURES.md` 最後一段。
- `candle_patterns.py`:K 線型態(陰陽線、前一根 K 棒、吞噬、烏雲罩頂、夜星等)加進來有沒有用(只用開發期)。結果寫在 `docs/FEATURES.md` 最後一段。
- `kr_paper_label_check.py`:韓股資料 × 論文的標籤,樣本數、三類比例跟論文 Table I 對不對得上。結果寫在 `docs/KR_DATA.md`。
- `final_test.py`:重現最終測試(2024–2026)的數字。結果寫在 `docs/FINAL_TEST.md`。注意:測試期只拿來評估,不要拿來改模型。
- `sota_label_breakdown.py`:SOTA 標籤的三類平均 AUROC 拆成每一類(為什麼比主標籤高)。結果寫在 `docs/FINAL_TEST.md`。
- `label_sensitivity.py`:標籤敏感度(急漲門檻 10/15/20%、天數 10/20/30、上下線 ±7/10/13%,只用開發期)。結果寫在 `docs/LABEL_SENSITIVITY.md`。
- `settings_check.py`:報告設定再檢查(只用開發期):巢狀調參 40 組、樣本權重(平均獨特性)、門檻與機率、2019–2020 兩個驗證年、模型分數十等分。結果寫在 `docs/SETTINGS_CHECK.md`;`--quick` 約 1 分鐘只測程式。
- `market_check.py`:外部資料的研究(只用開發期):大盤波動三等分的反轉比例(2019–2023 探索、2016–2018 確認)、扣掉大盤的標籤看效果還在不在。外部特徵加進模型用 `try_features.py twrisk.features:market_features`。結果寫在 `docs/MARKET_CHECK.md`;`--placebo` 只測程式。
- `training_years.py`:十年資料包多了 2016–2018 年的訓練資料,開發期、測試期的 AUROC 各變多少(同一批事件,只改訓練從哪一年開始)。結果寫在 `docs/FINAL_TEST.md`「跟第一次跑比」。
- `dynamics_check.py`:特徵的方向和加速度(66 個特徵各自的近 5 天變化、變化的變化,加上大盤 9 個指標,一共 225 個)有沒有比 66 個好:開發期四組、三級判準、拆解(同一天挑股票 vs 挑日子);`--confirm` 是 2017–2018 往回測。特徵在 `twrisk.features.dynamics`,也可以用 `try_features.py twrisk.features:dynamics_features`。結果寫在 `docs/DYNAMICS_CHECK.md`;`--quick` 只測程式。
