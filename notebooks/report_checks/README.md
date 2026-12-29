# 報告數字核對

期末報告裡、正式結果表沒有直接給的數字，在這裡用正式流程重算。每支程式先確認主模型分數對得回 Brian 發布的逐年結果，再把算出來的數字跟報告並排，存成 `*_check.csv`。

| 程式 | 報告哪裡 | 對上幾個 | 套件版本 |
|---|---|---:|---|
| `rally_rule.py` | §3.1.4、表 3.2：為什麼選「5 天漲 15%」 | 47／48 | 不訓練模型 |
| `weaker_2024.py` | §6.1.1、圖 6.2：2024 年為什麼比較低 | 37／38 | xgboost 3.1.1 或 3.2.0 |
| `p310_margin_2019_2020.py` | §6.6：2019、2020 年拿掉融資融券 | 見下面 | xgboost 3.1.1 或 3.2.0 |
| `data_errors.py` | §7.3：拿掉前兩個資料錯誤的 32 個事件重訓 | 10／10 | xgboost 3.1.1 或 3.2.0 |
| `table_1_2.py` | 表 1.2 標 rerun 的數字 | 15／15 | xgboost 3.4.1 |
| `three_cases.py` | §6.9 三個例子 | 4／4 | xgboost 3.4.1 |
| `external_inputs.py` | §5.1.1、表 5.3、圖 5.2：九個外部市場輸入跟反轉比例的關係（只用 2016–2023） | 72／72 | 不訓練模型 |
| `build_event_dataset.py` | 產生公開的事件資料集（[`docs/DATASET.md`](../../docs/DATASET.md)） | — | xgboost 3.1.1 或 3.2.0 |
| `train_from_dataset.py` | 只用事件資料集重訓主模型，不用股價資料 | — | xgboost 3.1.1 或 3.2.0 |

`common.py` 是共用的載入、訓練、重抽；`known_data_errors.csv` 是受四個資料錯誤影響的 130 個事件；`input_definitions.csv` 是輸入欄位的英文定義。

沒對上的 2 個都差在最後一位（另外兩個是四捨五入寫錯，報告定稿已改成 35% 和 51%）：

| 報告寫的 | 重算 | 原因 |
|---|---|---|
| 2024 年差距的區間上緣 −0.002 | −0.0015 | 剛好在進位的邊上 |
| 2016–2018 年區間下緣 4.3 | 4.25 | 剛好在進位的邊上，重抽的誤差 |

## 怎麼跑

```
set TWDATA_HOME=<資料包資料夾，裡面有 tidy/>
python -B notebooks/report_checks/weaker_2024.py
```

- 資料包指紋要是 `e0d7b104ee98`，不是就停。`train_from_dataset.py` 不用資料包，只要事件資料集。
- 特徵程式固定用 Brian 凍結的那份（`sources/feature_source_7ccd418`），模型、種子都直接 import 他的 `experiment_core.py`，不改他的檔案。
- 第一次會先建特徵和分數（存在 `data/report_checks/`，不進版控；分數照 xgboost 版本分開存），之後每支不到 1 分鐘。
- 為什麼要兩個 xgboost 版本：正式結果是 3.1.1（3.2.0 分數完全一樣），表 1.2 和 §6.9 當時用 3.4.1，逐年 AUROC 最多差 0.005、單一事件的分數會差更多。
- 2026-12-28 跑過：xgboost 3.2.0（scikit-learn 1.8.0、pandas 2.3.3）和 xgboost 3.4.1（scikit-learn 1.9.1）。2026-12-29 補 `external_inputs.py`，並照報告定稿重跑 `weaker_2024.py`。
- `external_inputs.py`：同一天的事件外部輸入都一樣，三等分的切點可能落在同一天裡面，這時照（日期、股票代號）的順序分；換順序，比例和區間的最後一位會動。結果在 `external_inputs_thirds.csv`。

為什麼不放 `notebooks/danny/`：Brian 的凍結檢查會比對 `notebooks/danny/` 底下所有 `.py` 的雜湊，多一個檔案就會讓他的 `check()` 失敗。

## 拿掉融資融券（`p310_margin_2019_2020.csv`）

差 = 拿掉融資融券（195 個）− 全部（225 個）；負的代表融資融券有幫助。

| 驗證年 | 差 | 95% 區間 |
|---|---:|---|
| 2019 | −0.0003 | −0.0105～+0.0088 |
| 2020 | +0.0043 | −0.0024～+0.0093 |
| 2021–2023 平均 | −0.0074 | −0.0109～−0.0036 |
| 五年平均 | −0.0036 | −0.0069～−0.0008 |

2021–2023 跟 `brian/.../ablation_intervals.csv`（no_margin195）一樣；2019、2020 主模型 AUROC 跟 `earlier_year_validation.csv` 一樣。
`docs/SETTINGS_CHECK.md` 第 5 節的 +0.002、+0.004 是另一件事：舊主模型（LightGBM、66 個特徵）在 56 個技術指標上加 10 個融資融券。兩組數字都能重跑出來，不要混用。
