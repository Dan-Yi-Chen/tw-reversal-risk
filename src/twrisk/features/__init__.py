"""特徵工程 —— 共用區。

放「會被別人 import 的特徵計算」,例如均線乖離、波動度、融資使用率變化。
還在試的做法先放自己的 notebooks/,確定要用了再搬進來。

## 三條規矩(每一條都對應一個常見的錯)

1. **只能用當天收盤以前的資料**(point-in-time)。
   算第 t 天的特徵時,任何用到 t+1 以後資料的寫法都是前視(look-ahead)——
   回測會好看得不像話,上線就完全失效。
   最常見的地雷:`df["x"].rolling(20).mean()` 是對的,但 `.shift(-1)`、
   `center=True`、或用整段資料算標準化(`(x - x.mean()) / x.std()`)都會偷看未來。

2. **融資融券是盤後公布的**。第 t 天的融資餘額只能拿來預測 t+1 以後,
   不能拿來解釋第 t 天自己的報酬。

3. **算報酬一律用 `adj_close`**,不要用 `close` —— 否則除權息那天會出現假跌。

建議每個特徵函式都吃 `load_prices()` 的輸出、回傳以 (date, code) 為鍵的 DataFrame,
這樣大家的特徵可以直接 merge 在一起。
"""
from .candle import CANDLE_FEATURES, candle_features
from .dynamics import (BREADTH_FEATURES, DYNAMICS_FEATURES, FROZEN_66, STOCK_DYNAMICS, breadth_by_date,
                       breadth_features, dynamics_features, stock_dynamics)
from .margin import MARGIN_FEATURES, margin_features
from .market import MARKET_FEATURES, market_by_date, market_features
from .paper import PAPER_FEATURES, paper_features
from .technical import FEATURES, technical_features

__all__ = ["FEATURES", "technical_features", "MARGIN_FEATURES", "margin_features", "PAPER_FEATURES", "paper_features",
           "CANDLE_FEATURES", "candle_features", "MARKET_FEATURES", "market_features", "market_by_date",
           "FROZEN_66", "STOCK_DYNAMICS", "BREADTH_FEATURES", "DYNAMICS_FEATURES",
           "stock_dynamics", "breadth_by_date", "breadth_features", "dynamics_features"]
