# 事件、標籤與切資料

三個人的模型都要用**同一份事件、同一套標籤、同一種切法**，結果才能比。
全部由 `twrisk.labels` 和 `twrisk.splits` 產生，**不要在自己的 notebook 另外算一份**。

## 怎麼用

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, class_table, MAIN, KANG_KIM
from twrisk.splits import walk_forward, final_split

px = load_prices(adjust=True)
ev = find_events(px)                        # 急漲後第一根下跌的事件
main = make_labels(px, MAIN, at=ev)         # 主標籤
sota = make_labels(px, KANG_KIM, at=ev)     # SOTA 標籤（事件）
sota_all = make_labels(px, KANG_KIM)        # SOTA 標籤（每個交易日都標，論文原本的設定）

print(class_table(main))                    # 每年各類的比例

for name, tr, va in walk_forward(main):     # 開發期三輪
    ...                                     # 用 main[tr] 訓練、main[va] 驗證
```

每張表都以 `(code, date)` 為鍵，`date` 是**做預測的那一天**。特徵也用同一個鍵，直接 merge。

## 事件

第 t 天是高點，第 t+1 天做預測：

- `P(t) = max P(t−5 … t)`：第 t 天是 t−5 到 t 之間的最高收盤
- `P(t) / P(t−5) − 1 ≥ 15%`：5 個交易日內漲了至少 15%
- `P(t+1) < P(t)`：隔天第一次收跌，跌多少都算

P 是除權息還原收盤價。參數只用 2019–2023 年決定，不要改。
門檻、天數、上下線換成別的數字會怎樣（只是分析，主標籤不改）：見 [`LABEL_SENSITIVITY.md`](LABEL_SENSITIVITY.md)。

![事件與標籤示意圖](figures/zh/01_event_label.png)

示意圖，不是真的股價。照台股習慣，紅色是漲、綠色是跌。英文版在 `figures/en/01_event_label.png`。

## 兩套標籤

教授要求在**相同的標籤**下贏過 SOTA，所以標籤有兩套：主標籤是我們的研究問題，SOTA 標籤用來跟 SOTA 的模型比。

| | `MAIN`（本專題） | `KANG_KIM`（SOTA） |
|---|---|---|
| 出處 | 題目定義 3.1 版 | Kang & Kim (2025), arXiv:2504.02249（預印本） |
| 起點 | 預測當天的收盤價 | 同左 |
| 兩條線 | ±10% | ±9% |
| 看幾天 | 之後 20 個交易日 | 之後 29 個交易日 |
| 怎麼算碰線 | 收盤價 | 盤中最高價 / 最低價 |
| y = 1 | 先跌到下面那條（反轉） | 先跌到下面那條（stop_loss） |
| y = 0 | 先漲到上面那條（延續） | 先漲到上面那條（take_profit） |
| 都沒碰到 | 第 20 天收盤 ≤ 起點記 1，否則記 0 | y = 2（time_limit） |
| 同一天兩條都碰到 | 收盤價不會發生 | time_limit（照論文） |

`KANG_KIM` 的參數照論文**一個都不改**，這樣才算「相同的標籤」。論文沒寫起點用哪一天的價格，這裡用被標記那一天的收盤價。

2019–2023 年（開發期）的比例：

| | 個數 | y = 1 | y = 0 | 都沒碰到 |
|---|---:|---:|---:|---:|
| `MAIN`，事件 | 15,040 | 52.0% 反轉 | 48.0% 延續 | 24.4%（已依方向歸類） |
| `KANG_KIM`，事件 | 15,037 | 45.1% 停損 | 49.8% 停利 | 5.1% 時間到 |
| `KANG_KIM`，每個交易日 | 2,089,267 | 24.8% 停損 | 38.4% 停利 | 36.8% 時間到 |

## 時間點

- 預測時點是 t+1 收盤、**當天資料都公布之後**，t+1 的融資融券也能用。
- 標籤只看預測日之後的價格。`label_end` 是標籤看的最後一天。

## 切資料

訓練樣本的 `label_end` 必須早於下一段的第一天，跨過切點的樣本會被清掉：

| 輪次 | 訓練 | 驗證 |
|---|---|---|
| 1 | 2019–2020 | 2021 |
| 2 | 2019–2021 | 2022 |
| 3 | 2019–2022 | 2023 |
| 最終（只做一次） | 2019–2023 | 2024 以後 |

主標籤每輪被清掉的事件是 310 / 302 / 186 個，佔 1.5–5.3%。`split_summary(main)` 會印出來。

## 測試期保護（重要）

2024-01-01 以後的標籤**預設遮掉**（`y` 是空值）。那段是最後只測一次的考卷，平常不要看。
最終評估時才寫 `make_labels(..., include_holdout=True)`，再用 `final_split()`。
**2026-10-27 已經做過最終評估**（結果見 [`FINAL_TEST.md`](FINAL_TEST.md)），之後的 2024–2026 數字都要註明「測試期已經看過」。

## 跟 SOTA 比的規則

1. 同一份資料、同一個標籤（`KANG_KIM`）、同一套切法。
2. SOTA 的模型照論文重做：XGBoost＋論文列的技術指標；LSTM 吃前 100 天的開高低收量。
3. 調參的預算兩邊一樣。
4. 用論文的指標（macro-F1、accuracy、AUC），再加上我們的。
5. 按交易日重抽樣算差距的信賴區間，每一年都贏、換隨機種子也一樣，才算贏。
6. 兩個場景都比：每個交易日都標（論文設定），以及只標急漲事件（我們的問題）。
7. 論文是韓股，所以也要在韓股上比（資料：[`KR_DATA.md`](KR_DATA.md)）。注意：照論文寫的 `KANG_KIM` 在韓股上「時間到」只有約 17%，論文是 36%，要先決定用哪一種定義，見 KR_DATA.md「跟論文的標籤對不上」。
