"""韓股資料的資料夾位置與常數。

預設放在台股資料夾底下的 `kr/`(`data/kr/`;有設 `TWDATA_HOME` 的話跟著走),
也可以用環境變數 `KRDATA_HOME` 換掉。
🔴 不放在 `data/tidy/` 裡:`twdata import-data` 會把整個 `data/tidy/` 換掉,韓股資料會被一起搬走。
"""
from __future__ import annotations

import os
from pathlib import Path

from twdata import config as TW

HOME = Path(os.environ.get("KRDATA_HOME") or (TW.HOME / "kr"))
RAW = HOME / "raw"                    # 不可變:抓下來原樣存
RAW_KIND = RAW / "kind"               # 股票清單(KIND,韓國交易所公開資訊網,不用登入)
RAW_NAVER = RAW / "naver"             # 每檔一個檔:Naver 金融日 K(論文用的同一個來源)
TIDY = HOME / "tidy"                  # 可重建:全部由 RAW 產生
META = HOME / "_meta"

START = "2000-01-01"                  # 論文從 2006 年開始;前面留給指標暖機(240 天 EMA、LSTM 的 100 天視窗)
# Naver 的收盤價到 2026-09-11 都跟交易所(KRX)一模一樣;2026-09-14 起改成含 Nextrade(第二家交易所,
# 盤後交易到晚上 8 點)的整合價,跟 KRX 收盤對不上。口徑不同的資料不混進來,所以 build 只收到這一天。
# (成交量 2024-06 起就比 KRX 多 0.1~1.4%,2026-09 起多 3~5%;收盤價沒有受影響)
CONSISTENT_UNTIL = "2026-09-11"
MARKETS = {"유가증권": "KOSPI", "코스닥": "KOSDAQ", "코넥스": "KONEX"}
KEEP_MARKETS = ("KOSPI", "KOSDAQ")    # 論文只用 KOSPI + KOSDAQ;KONEX(創新板)不收
INDEXES = ("KOSPI", "KOSDAQ")         # 指數也抓(大盤對照、交易日曆)


def ensure_dirs() -> None:
    for d in (RAW_KIND, RAW_NAVER, TIDY, META):
        d.mkdir(parents=True, exist_ok=True)
