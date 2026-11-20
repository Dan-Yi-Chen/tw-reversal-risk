"""📐 **所有 tidy 表的規格唯一正本。**

任何人新增欄位、改型別、加一張表,**只能改這個檔**,不要在各自的 build 函式裡自己定義。
`build.py` 在寫出每張表之前都會呼叫 `validate()`,規格對不上就直接報錯,不會寫出去。

## 三條命名規則(三個人都要遵守)

1. **單位寫進欄名**:`volume_shares` 不是 `volume`、`turnover_twd` 不是 `amount`。
   沒有人會誤用一個名字裡就寫著單位的欄位。台股資料最經典的事故就是成交量的
   「股 / 張」搞混了 1000 倍而沒人發現。
2. **代號一律 `code`,字串,只有代號**。不要 `stock_id`、不要 `代號 名稱`。
   公司改名時「代號 名稱」會變成兩個不同的鍵,接起來就是兩欄半截資料。
3. **日期一律 `date`,`datetime64[ns]`**。除權息事件表例外叫 `ex_date`(它不是交易日)。

## 加一張新表的步驟

1. 在這裡加一個 `Table(...)`
2. 寫 `build_xxx()` 回傳符合規格的 DataFrame
3. 在 `registry.py` 註冊
就這樣。`build`、`doctor`、CLI 都會自動認得。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str          # pandas dtype 字串;"" = 不檢查
    unit: str           # 人看的單位說明,"" = 無單位
    desc: str
    required: bool = True


@dataclass(frozen=True)
class Table:
    name: str
    key: tuple[str, ...]
    columns: tuple[Column, ...]
    desc: str

    @property
    def required_names(self) -> list[str]:
        return [c.name for c in self.columns if c.required]

    def to_markdown(self) -> str:
        head = f"### `{self.name}` — {self.desc}\n\n鍵:{' + '.join(f'`{k}`' for k in self.key)}\n\n"
        head += "| 欄位 | 型別 | 單位 | 說明 |\n|---|---|---|---|\n"
        for c in self.columns:
            opt = "" if c.required else "(選填)"
            head += f"| `{c.name}`{opt} | {c.dtype or '—'} | {c.unit or '—'} | {c.desc} |\n"
        return head


PRICES = Table(
    "prices", ("date", "code"),
    (
        Column("date", "datetime64[ns]", "", "交易日"),
        Column("code", "object", "", "證券代號(四位數字字串,**只有代號**)"),
        Column("market", "object", "", "TWSE / TPEX。**當天**掛牌的市場 —— 上櫃轉上市的股票轉板前是 TPEX", required=False),
        Column("open", "float64", "元", "開盤價(未還原)"),
        Column("high", "float64", "元", "最高價(未還原)"),
        Column("low", "float64", "元", "最低價(未還原)"),
        Column("close", "float64", "元", "收盤價(未還原)"),
        Column("volume_shares", "Int64", "**股**", "成交量。不是張 —— 張要再除以 1000"),
        Column("turnover_twd", "Int64", "元", "成交金額"),
        Column("trades", "Int64", "筆", "成交筆數", required=False),
        Column("source", "object", "", "finmind / twse。交易所補的列只在成交量口徑相同的市場(上市)保留量能;"
                                       "上櫃補的列量能欄留空,見 config.EXCHANGE_VOLUME_MATCHES_FINMIND"),
        Column("listed", "boolean", "",
               "當天是否在交易所的收盤行情裡(= 當天上市櫃)。False = 興櫃時期;"
               "<NA> = 那天缺交易所快照、判斷不了。load_prices 預設只留 True 與 <NA>"),
        Column("exch_confirmed", "boolean", "",
               "交易所當天的行情有成交、收盤價相同。False = 交易所有這一檔但當天沒成交或價格不同;"
               "<NA> = 沒有交易所行情可對,或這列沒有價格", required=False),
    ),
    "日頻行情。**未還原權值** —— 還原在 load_prices(adjust=True) 才套",
)

UNIVERSE = Table(
    "universe", ("code",),
    (
        Column("code", "object", "", "證券代號"),
        Column("name", "object", "", "證券名稱(只在這裡,不要混進 prices)", required=False),
        Column("isin", "object", "", "國際證券辨識號碼", required=False),
        Column("listing_date", "datetime64[ns]", "",
               "**目前這個掛牌**的上市(櫃)日。🔴 上櫃轉上市、創新板轉板、換發新股後會變成新日期 —— "
               "**不能拿來判斷某天有沒有上市**,那個看 prices.listed", required=False),
        Column("market", "object", "", "TWSE / TPEX", required=False),
        Column("board", "object", "", "分段(股票 / 創新板 / ETF / 臺灣存託憑證…)", required=False),
        Column("industry", "object", "", "產業別", required=False),
        Column("cfi_code", "object", "", "ISO 10962 分類碼。ES* = 股權", required=False),
        Column("is_common_stock", "bool", "", "是否普通股(CFI 以 ES 開頭),含創新板"),
        Column("is_innovation_board", "bool", "", "是否創新板", required=False),
        Column("is_listed_now", "bool", "", "是否仍在最新名冊。False = 已下市,**歷史一律保留**", required=False),
    ),
    "證券名冊與生命週期。判斷下市**必須**對照完整名冊(含 ETF/存託憑證),否則會誤判",
)

CORP_ACTIONS = Table(
    "corp_actions", ("code", "ex_date"),
    (
        Column("code", "object", "", "證券代號"),
        Column("ex_date", "datetime64[ns]", "", "除權息交易日;減資 / 面額變更是恢復買賣日"),
        Column("pre_close", "float64", "元", "事件前收盤價(減資 / 面額變更 = 停止買賣前收盤價)"),
        Column("ref_price", "float64", "元",
               "還原用參考價。除權息 = 減除股利參考價(現金增資的理論除權不算);減資 / 面額變更 = 恢復買賣參考價"),
        Column("ref_theoretical", "float64", "元",
               "交易所表上的除權息參考價(含現金增資的理論除權,只供對照,不拿來還原)", required=False),
        Column("factor", "float64", "", "還原因子 = ref_price ÷ pre_close"),
        Column("kind", "object", "", "權 / 息 / 權息 / 除權 / 除息 / 除權息 / 減資 / 面額變更", required=False),
        Column("market", "object", "", "TWSE / TPEX", required=False),
    ),
    "除權息、減資與面額變更事件。還原方式見 corporate_actions.py",
)

DISPOSITION = Table(
    "disposition", ("code", "date"),
    (
        Column("code", "object", "", "證券代號"),
        Column("date", "datetime64[ns]", "", "日期"),
        Column("disp_announced", "bool", "", "**公告**處置中。不是 is_disposed —— 交易所不回頭改寫提前解除"),
        Column("disp_end_is_scheduled", "bool", "", "結束日是排程值不是實際值", required=False),
        Column("reason", "object", "", "處置條件", required=False),
    ),
    "處置股旗標。**標記優於刪除**:處置期間價格是真的,只是撮合方式不同",
)

MARGIN = Table(
    "margin", ("code", "date"),
    (
        Column("code", "object", "", "證券代號"),
        Column("date", "datetime64[ns]", "", "日期。⚠️ 盤後公布 —— 不可用同日融資解釋同日報酬(前視)"),
        Column("margin_balance", "float64", "張", "融資餘額"),
        Column("margin_limit", "float64", "張", "融資限額。停止融資(來源註記 O)那天記 0 —— 來源 2017-08-11 以前照樣給限額,整理時統一(見 DATA_HAZARDS 第 14 條)", required=False),
        Column("margin_buy", "float64", "張", "融資買進", required=False),
        Column("margin_sell", "float64", "張", "融資賣出", required=False),
        Column("short_balance", "float64", "張", "融券餘額", required=False),
        Column("short_buy", "float64", "張", "融券買進", required=False),
        Column("short_sell", "float64", "張", "融券賣出", required=False),
        Column("margin_util", "float64", "比例", "融資使用率 = 餘額 ÷ 限額。已對股本正規化,比絕對餘額好用", required=False),
    ),
    "融資融券餘額。候選假說之一(未驗證):上漲後融資高 → 斷頭賣壓 → 急殺",
)

MARKET = Table(
    "market", ("series", "date"),
    (
        Column("series", "object", "", "序列代號:TAIEX、TPEX、KOSPI、KOSDAQ、SP500、NASDAQ、SOX、VIX、GOLD、WTI、BRENT、USDTWD、UST10Y"),
        Column("date", "datetime64[ns]", "", "該市場當地的交易日"),
        Column("open", "float64", "見 unit", "開盤(只有收盤的序列是空值)", required=False),
        Column("high", "float64", "見 unit", "最高", required=False),
        Column("low", "float64", "見 unit", "最低", required=False),
        Column("close", "float64", "見 unit", "收盤 / 當天的值。WTI 2020-04-20 是負的,是真的"),
        Column("usable_from", "datetime64[ns]", "",
               "台股哪一天收盤後可以用:台股、韓股 = date;美國收盤的序列 = date + 1 天。**合併一律用這欄**,不要用 date"),
        Column("unit", "object", "", "單位(長表各序列不同,所以放這裡):點、美元/盎司、美元/桶、新台幣/美元、%"),
        Column("source", "object", "", "來源:finmind、naver、cboe、fred"),
    ),
    "外部市場資料(指數、VIX、黃金、油價、匯率、美債殖利率),每個序列每天一列。說明見 market.py",
)

ALL_TABLES: dict[str, Table] = {t.name: t for t in (PRICES, UNIVERSE, CORP_ACTIONS, DISPOSITION, MARGIN, MARKET)}


class SchemaError(ValueError):
    """規格不符。**不要 catch 掉繼續寫檔** —— 寧可 build 失敗,也不要寫出壞資料。"""


def validate(df: pd.DataFrame, table: Table, *, strict_dtype: bool = False) -> pd.DataFrame:
    """檢查並回傳(可能經過型別校正的)DataFrame。

    strict_dtype=False(預設):型別不合會嘗試轉換,轉不動才報錯。
    空表直接放行 —— 「還沒抓」跟「抓錯」是兩件事。
    """
    if df.empty:
        return df
    missing = [c for c in table.required_names if c not in df.columns]
    if missing:
        raise SchemaError(
            f"[{table.name}] 缺少必要欄位 {missing}\n"
            f"  實際有的欄位:{sorted(df.columns)}\n"
            f"  規格定義在 schema.py 的 {table.name.upper()};要改欄位請改那裡,不要改 build 函式。")

    for col in table.columns:
        if col.name not in df.columns or not col.dtype:
            continue
        actual = str(df[col.name].dtype)
        if actual == col.dtype:
            continue
        if strict_dtype:
            raise SchemaError(f"[{table.name}.{col.name}] 型別應為 {col.dtype},實際 {actual}")
        try:
            df[col.name] = df[col.name].astype(col.dtype)
        except (TypeError, ValueError) as e:
            raise SchemaError(
                f"[{table.name}.{col.name}] 型別 {actual} 轉不成規格要求的 {col.dtype}:{e}") from e

    dup = df.duplicated(subset=list(table.key)).sum()
    if dup:
        raise SchemaError(
            f"[{table.name}] 鍵 {table.key} 重複 {dup:,} 列 —— 鍵必須唯一。"
            f"通常是合併多來源時沒去重,或是把『代號 名稱』當成鍵。")
    return df


def schema_markdown() -> str:
    """產生 docs/SCHEMA.md 的內容。規格改了跑 `twdata schema` 就會同步。"""
    out = ["# Tidy 表規格", "",
           "> 🤖 這份文件由 `twdata schema` 從 `src/twdata/schema.py` 自動產生,**不要手改**。",
           "> 改規格請改那個 Python 檔,再跑一次指令。", ""]
    for t in ALL_TABLES.values():
        out.append(t.to_markdown())
    return "\n".join(out)
