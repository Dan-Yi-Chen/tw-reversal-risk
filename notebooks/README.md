# 個人區

每個人一個資料夾,**放自己的探索與實驗**。這裡的東西:

- ✅ 可以直接 `git push` 到 `main`,不用開 Pull Request
- ✅ 可以亂試、可以留失敗的嘗試
- ❌ **不要去改別人資料夾裡的檔案** —— 要用別人的東西,複製一份到自己資料夾
- ❌ 不要放資料檔(`.parquet` / `.csv` / `.json.gz`),已經在 `.gitignore` 裡擋掉了

確定要給大家用的程式,請整理後搬到 `src/twrisk/`(共用區),那邊要走 PR。

## 讀資料

```python
from twdata import load_prices, load_universe, load_margin

px = load_prices("2021-09-01", adjust=True, with_margin=True)
```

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
