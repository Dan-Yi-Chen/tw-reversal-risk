# Tidy 表規格

> 🤖 這份文件由 `twdata schema` 從 `src/twdata/schema.py` 自動產生,**不要手改**。
> 改規格請改那個 Python 檔,再跑一次指令。

### `prices` — 日頻行情。**未還原權值** —— 還原在 load_prices(adjust=True) 才套

鍵:`date` + `code`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `date` | datetime64[ns] | — | 交易日 |
| `code` | object | — | 證券代號(四位數字字串,**只有代號**) |
| `market`(選填) | object | — | TWSE / TPEX。**當天**掛牌的市場 —— 上櫃轉上市的股票轉板前是 TPEX |
| `open` | float64 | 元 | 開盤價(未還原) |
| `high` | float64 | 元 | 最高價(未還原) |
| `low` | float64 | 元 | 最低價(未還原) |
| `close` | float64 | 元 | 收盤價(未還原) |
| `volume_shares` | Int64 | **股** | 成交量。不是張 —— 張要再除以 1000 |
| `turnover_twd` | Int64 | 元 | 成交金額 |
| `trades`(選填) | Int64 | 筆 | 成交筆數 |
| `source` | object | — | finmind / twse。⚠️ 混用來源時成交量口徑會不同 |
| `listed` | boolean | — | 當天是否在交易所的收盤行情裡(= 當天上市櫃)。False = 興櫃時期;<NA> = 那天缺交易所快照、判斷不了。load_prices 預設只留 True 與 <NA> |

### `universe` — 證券名冊與生命週期。判斷下市**必須**對照完整名冊(含 ETF/存託憑證),否則會誤判

鍵:`code`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `name`(選填) | object | — | 證券名稱(只在這裡,不要混進 prices) |
| `isin`(選填) | object | — | 國際證券辨識號碼 |
| `listing_date`(選填) | datetime64[ns] | — | **目前這個掛牌**的上市(櫃)日。🔴 上櫃轉上市、創新板轉板、換發新股後會變成新日期 —— **不能拿來判斷某天有沒有上市**,那個看 prices.listed |
| `market`(選填) | object | — | TWSE / TPEX |
| `board`(選填) | object | — | 分段(股票 / 創新板 / ETF / 臺灣存託憑證…) |
| `industry`(選填) | object | — | 產業別 |
| `cfi_code`(選填) | object | — | ISO 10962 分類碼。ES* = 股權 |
| `is_common_stock` | bool | — | 是否普通股(CFI 以 ES 開頭),含創新板 |
| `is_innovation_board`(選填) | bool | — | 是否創新板 |
| `is_listed_now`(選填) | bool | — | 是否仍在最新名冊。False = 已下市,**歷史一律保留** |

### `corp_actions` — 除權息事件。🔴 **不含減資與面額變更** —— 那些由 doctor 的『無法解釋的跳空』標示出來

鍵:`code` + `ex_date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `ex_date` | datetime64[ns] | — | 除權息交易日 |
| `pre_close` | float64 | 元 | 除權息前收盤價 |
| `ref_price` | float64 | 元 | 除權息參考價 |
| `factor` | float64 | — | 還原因子 = 參考價 ÷ 前收盤價 |
| `kind`(選填) | object | — | 權 / 息 / 除權息 |
| `market`(選填) | object | — | TWSE / TPEX |

### `disposition` — 處置股旗標。**標記優於刪除**:處置期間價格是真的,只是撮合方式不同

鍵:`code` + `date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `date` | datetime64[ns] | — | 日期 |
| `disp_announced` | bool | — | **公告**處置中。不是 is_disposed —— 交易所不回頭改寫提前解除 |
| `disp_end_is_scheduled`(選填) | bool | — | 結束日是排程值不是實際值 |
| `reason`(選填) | object | — | 處置條件 |

### `margin` — 融資融券餘額。本專題的核心假說變數:上漲後融資高 → 斷頭賣壓 → 急殺

鍵:`code` + `date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `date` | datetime64[ns] | — | 日期。⚠️ 盤後公布 —— 不可用同日融資解釋同日報酬(前視) |
| `margin_balance` | float64 | 張 | 融資餘額 |
| `margin_limit`(選填) | float64 | 張 | 融資限額 |
| `margin_buy`(選填) | float64 | 張 | 融資買進 |
| `margin_sell`(選填) | float64 | 張 | 融資賣出 |
| `short_balance`(選填) | float64 | 張 | 融券餘額 |
| `short_buy`(選填) | float64 | 張 | 融券買進 |
| `short_sell`(選填) | float64 | 張 | 融券賣出 |
| `margin_util`(選填) | float64 | 比例 | 融資使用率 = 餘額 ÷ 限額。已對股本正規化,比絕對餘額好用 |
