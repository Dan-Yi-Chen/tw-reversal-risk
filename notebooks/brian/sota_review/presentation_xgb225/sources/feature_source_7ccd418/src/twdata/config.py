"""資料夾位置與全域常數 —— 所有模組都從這裡取路徑,不要在各自檔案裡拼路徑。

資料夾可以用環境變數 `TWDATA_HOME` 換掉(例如放到外接硬碟或共用磁碟),
預設是 repo 根目錄下的 `data/`。三個人只要都用預設值就會長一樣。
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("TWDATA_HOME") or (REPO_ROOT / "data"))

RAW = HOME / "raw"                    # 不可變:抓下來原樣存,只新增不修改
TIDY = HOME / "tidy"                  # 可重建:全部由 RAW 產生,砍掉重跑就好
META = HOME / "_meta"                 # 抓取紀錄

RAW_TWSE = RAW / "twse_daily"
RAW_TPEX = RAW / "tpex_daily"
RAW_ISIN = RAW / "isin"
RAW_CORP = RAW / "corp_actions"
RAW_DISP = RAW / "disposition"
RAW_MARKET = RAW / "market"           # 外部市場資料(指數、VIX、黃金、油價、匯率、美債),見 market.py

FETCH_LOG = META / "fetch_log.jsonl"

# 台股第一個有 JSON 端點的實用起點。再往前 TWSE 的資料格式會變,不保證解析得動。
EARLIEST = "2010-01-01"

# 只保留 4 位數字代號 = 普通股(含創新板)。ETF(00xxxx)、權證(6 位含字母)、
# 存託憑證等一律不進 raw —— 不是因為它們不重要,是因為全存下來一天 4.4MB、
# 十年 10GB,對三人小組的共用資料夾不合理。要改用 `--keep-all`。
# ⚠️ 這個濾網作用在**代號字面**,不是「今天還在市的清單」,所以**下市股票照樣留得下來**。
COMMON_STOCK_RE = r"^\d{4}$"

# 交易所直連的成交量跟 FinMind(主要來源)是不是同一個口徑。2019-01 ~ 2026-09 全面板實測:
# 上市兩邊 100.00% 相同(1,861,132 列);上櫃只有 10.37% 相同(1,517,141 列)——
# 櫃買的收盤行情只算一般交易的整股,FinMind 另含零股與盤外成交。
# build 用它決定「交易所補的列」成交量能不能留;doctor 用它檢查有沒有混到兩種口徑。
EXCHANGE_VOLUME_MATCHES_FINMIND = {"TWSE": True, "TPEX": False}


def ensure_dirs() -> None:
    for d in (RAW_TWSE, RAW_TPEX, RAW_ISIN, RAW_CORP, RAW_DISP, TIDY, META):
        d.mkdir(parents=True, exist_ok=True)
