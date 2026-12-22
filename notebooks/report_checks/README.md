# 報告數字核對

期末報告裡、正式結果表沒有直接給的數字，在這裡用正式流程重算，每支程式都會先對回正式結果才輸出。

| 程式 | 算什麼 | 對回哪裡 |
|---|---|---|
| `p310_margin_2019_2020.py` | 225 個特徵的 XGBoost 拿掉 30 個融資融券特徵，2019–2023 每個驗證年的 AUROC 差和 95% 區間 | 2021–2023 跟 `brian/.../ablation_intervals.csv`（no_margin195）一樣；2019、2020 主模型 AUROC 跟 `earlier_year_validation.csv` 一樣 |

## 怎麼跑

```
set TWDATA_HOME=<資料包資料夾，裡面有 tidy/ 和 raw/>
python -B notebooks/report_checks/p310_margin_2019_2020.py
```

- 資料包指紋要是 `e0d7b104ee98`，不是就停。
- 特徵程式固定用 Brian 凍結的那份（`sources/feature_source_7ccd418`），模型、種子、重抽方法都直接 import 他的 `experiment_core.py`，不改他的檔案。
- 不 import `analyse_xgb.py`（那支要 catboost），載入資料那段照它複製。
- 第一次會先建特徵（存在 `data/report_checks/`，不進版控），之後約 2 分鐘。
- 2026-12-22 跑過：xgboost 3.2.0、scikit-learn 1.8.0、pandas 2.3.3，自我檢查全過。

為什麼不放 `notebooks/danny/`：Brian 的凍結檢查會比對 `notebooks/danny/` 底下所有 `.py` 的雜湊，多一個檔案就會讓他的 `check()` 失敗。

## 結果（`p310_margin_2019_2020.csv`）

差 = 拿掉融資融券（195 個）− 全部（225 個）；負的代表融資融券有幫助。

| 驗證年 | 差 | 95% 區間 |
|---|---:|---|
| 2019 | −0.0003 | −0.0105～+0.0088 |
| 2020 | +0.0043 | −0.0024～+0.0093 |
| 2021–2023 平均 | −0.0074 | −0.0109～−0.0036 |
| 五年平均 | −0.0036 | −0.0069～−0.0008 |

`docs/SETTINGS_CHECK.md` 第 5 節的 +0.002、+0.004 是另一件事：舊主模型（LightGBM、66 個特徵）在 56 個技術指標上加 10 個融資融券。兩組數字都能重跑出來，不要混用。
