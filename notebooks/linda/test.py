from pathlib import Path
import pandas as pd

data_dir = Path("/Users/linda/Desktop/DSP/tw-reversal-risk/data/tidy")

for file in sorted(data_dir.glob("prices_*.parquet")):
    df = pd.read_parquet(file)

    has_listed = "listed" in df.columns

    missing_close = df["close"].isna().sum()

    invalid_ohlc = (
        (df["high"] < df["low"])
        | (df["open"] > df["high"])
        | (df["open"] < df["low"])
        | (df["close"] > df["high"])
        | (df["close"] < df["low"])
    ).sum()

    print(f"\n檔案：{file.name}")
    print(f"資料筆數：{len(df):,}")
    print(f"是否有 listed 欄位：{has_listed}")
    print(f"收盤價缺失：{missing_close:,}")
    print(f"OHLC 異常：{invalid_ohlc:,}")