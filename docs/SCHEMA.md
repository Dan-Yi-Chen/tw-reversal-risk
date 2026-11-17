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
| `source` | object | — | finmind / twse。交易所補的列只在成交量口徑相同的市場(上市)保留量能;上櫃補的列量能欄留空,見 config.EXCHANGE_VOLUME_MATCHES_FINMIND |
| `listed` | boolean | — | 當天是否在交易所的收盤行情裡(= 當天上市櫃)。False = 興櫃時期;<NA> = 那天缺交易所快照、判斷不了。load_prices 預設只留 True 與 <NA> |
| `exch_confirmed`(選填) | boolean | — | 交易所當天的行情有成交、收盤價相同。False = 交易所有這一檔但當天沒成交或價格不同;<NA> = 沒有交易所行情可對,或這列沒有價格 |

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

### `corp_actions` — 除權息、減資與面額變更事件。還原方式見 corporate_actions.py

鍵:`code` + `ex_date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `ex_date` | datetime64[ns] | — | 除權息交易日;減資 / 面額變更是恢復買賣日 |
| `pre_close` | float64 | 元 | 事件前收盤價(減資 / 面額變更 = 停止買賣前收盤價) |
| `ref_price` | float64 | 元 | 還原用參考價。除權息 = 減除股利參考價(現金增資的理論除權不算);減資 / 面額變更 = 恢復買賣參考價 |
| `ref_theoretical`(選填) | float64 | 元 | 交易所表上的除權息參考價(含現金增資的理論除權,只供對照,不拿來還原) |
| `factor` | float64 | — | 還原因子 = ref_price ÷ pre_close |
| `kind`(選填) | object | — | 權 / 息 / 權息 / 除權 / 除息 / 除權息 / 減資 / 面額變更 |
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

### `margin` — 融資融券餘額。候選假說之一(未驗證):上漲後融資高 → 斷頭賣壓 → 急殺

鍵:`code` + `date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `code` | object | — | 證券代號 |
| `date` | datetime64[ns] | — | 日期。⚠️ 盤後公布 —— 不可用同日融資解釋同日報酬(前視) |
| `margin_balance` | float64 | 張 | 融資餘額 |
| `margin_limit`(選填) | float64 | 張 | 融資限額。停止融資(來源註記 O)那天記 0 —— 來源 2017-08-11 以前照樣給限額,整理時統一(見 DATA_HAZARDS 第 14 條) |
| `margin_buy`(選填) | float64 | 張 | 融資買進 |
| `margin_sell`(選填) | float64 | 張 | 融資賣出 |
| `short_balance`(選填) | float64 | 張 | 融券餘額 |
| `short_buy`(選填) | float64 | 張 | 融券買進 |
| `short_sell`(選填) | float64 | 張 | 融券賣出 |
| `margin_util`(選填) | float64 | 比例 | 融資使用率 = 餘額 ÷ 限額。已對股本正規化,比絕對餘額好用 |

### `market` — 外部市場資料(指數、VIX、黃金、油價、匯率、美債殖利率),每個序列每天一列。說明見 market.py

鍵:`series` + `date`

| 欄位 | 型別 | 單位 | 說明 |
|---|---|---|---|
| `series` | object | — | 序列代號:TAIEX、TPEX、KOSPI、KOSDAQ、SP500、NASDAQ、SOX、VIX、GOLD、WTI、BRENT、USDTWD、UST10Y |
| `date` | datetime64[ns] | — | 該市場當地的交易日 |
| `open`(選填) | float64 | 見 unit | 開盤(只有收盤的序列是空值) |
| `high`(選填) | float64 | 見 unit | 最高 |
| `low`(選填) | float64 | 見 unit | 最低 |
| `close` | float64 | 見 unit | 收盤 / 當天的值。WTI 2020-04-20 是負的,是真的 |
| `usable_from` | datetime64[ns] | — | 台股哪一天收盤後可以用:台股、韓股 = date;美國收盤的序列 = date + 1 天。**合併一律用這欄**,不要用 date |
| `unit` | object | — | 單位(長表各序列不同,所以放這裡):點、美元/盎司、美元/桶、新台幣/美元、% |
| `source` | object | — | 來源:finmind、naver、cboe、fred |
