# 個人區

每個人一個資料夾,**放自己的探索與實驗**。這裡的東西:

- ✅ 可以直接 `git push` 到 `main`,不用開 Pull Request
- ✅ 可以亂試、可以留失敗的嘗試
- ❌ **不要去改別人資料夾裡的檔案** —— 要用別人的東西,複製一份到自己資料夾
- ❌ 不要放資料檔(`.parquet` / `.csv` / `.json.gz`),已經在 `.gitignore` 裡擋掉了

確定要給大家用的程式,請整理後搬到 `src/twrisk/`(共用區),那邊要走 PR。

## 從這裡開始

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, MAIN
from twrisk.splits import walk_forward

px = load_prices(adjust=True)            # 全部資料(2019 起)。不要加起始日:切資料要用 2019 年起的歷史
ev = find_events(px)                     # 急漲後第一根下跌的事件
lab = make_labels(px, MAIN, at=ev)       # y:1 = 反轉、0 = 延續(2024 年以後的遮掉)
print(lab["y"].notna().sum())            # 應該是 15040;對不上就是資料不是最新那一份

from twrisk.features import technical_features
lab = lab.merge(technical_features(px), on=["code", "date"], how="left")   # 加上 71 個技術指標特徵(日 K + 週 K)

for name, tr, va in walk_forward(lab):   # 三輪:驗證 2021、2022、2023
    ...                                  # lab[tr] 拿來訓練、lab[va] 拿來驗證
```

- 要融資融券:`load_prices(adjust=True, with_margin=True)`
- 特徵用 `code`、`date` 跟 `lab` 合併(`date` 是做預測的那一天)
- 模型結果用 `twrisk.evaluate` 算,說明在 `docs/EVALUATION.md`

## 新組員加自己的資料夾

```bash
mkdir notebooks/你的名字
```

然後放一個 `README.md` 寫你在做什麼,推上去就好。

## Jupyter 小提醒

`.ipynb` 會把**執行結果**(包含圖和輸出)一起存進檔案,很容易變得很大,
而且別人一打開就跟你的版本衝突。推之前建議先清掉輸出:

```bash
jupyter nbconvert --clear-output --inplace notebooks/你的名字/*.ipynb
```
