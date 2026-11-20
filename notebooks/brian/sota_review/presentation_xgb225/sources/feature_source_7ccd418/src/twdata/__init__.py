"""台股公開資料下載與清洗(上市 / 上櫃 / 創新板)。

平常只需要:

    from twdata import load_prices, load_universe
    px = load_prices("2020-01-01", adjust=True)

抓資料請用命令列 `twdata all --from 2020-01-01`。
"""
from .load import load_margin, load_market, load_prices, load_table, load_universe, market_asof

__all__ = ["load_prices", "load_universe", "load_margin", "load_table", "load_market", "market_asof"]
__version__ = "0.1.0"
