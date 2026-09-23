"""處置股與注意股 —— 產生「這檔在這一天是不是處置中」的旗標。

## 為什麼要標,而不是刪掉

處置期間的股票採**人工管制撮合**(每 5 或 20 分鐘撮合一次)、可能要預收款券。
成交價還是真的,但「這個價格買得到嗎」的答案不一樣。
對研究來說正確的做法是**標記成一個欄位**,讓你可以選擇要不要排除,
而不是在資料層就把它刪掉(刪掉就永遠救不回來,而且會製造另一種選擇偏誤)。

## 🔴 公告的結束日**不等於**實際結束日

2026-08-10 起的處置新制把處置期間砍半(5/7 個營業日),而且允許**提前解除**。
問題是:交易所的公告 API **不會回頭改寫已經發布的紀錄** ——
一檔股票提前解除處置之後,舊公告裡的「處置起迄時間」還是寫原本的結束日。
直接採信那個結束日,就會把已經恢復正常交易的日子誤標成處置中。

所以這裡的欄位刻意叫 `disp_announced`(公告處置中)而不是 `is_disposed`,
並且另外給 `disp_end_is_scheduled=True` 提醒你那是排程結束日不是實際結束日。
要精確的話得再比對「恢復正常交易」公告,本專案沒做。

來源 https://www.twse.com.tw/rwd/zh/announcement/punish?startDate=&endDate=
"""
from __future__ import annotations

import datetime as dt
import re

import pandas as pd

from . import config as C
from .net import get_json, load_gz_json, polite_sleep, save_gz_json
from .parse import roc_to_iso, rows_to_records

TWSE_URL = ("https://www.twse.com.tw/rwd/zh/announcement/punish"
            "?startDate={s}&endDate={e}&response=json")
_COLS = {"公布日期": "announce_date", "證券代號": "code", "證券名稱": "name",
         "處置條件": "reason", "處置起迄時間": "period", "處置措施": "measure"}


def _quarters(start: dt.date, end: dt.date):
    y, m = start.year, ((start.month - 1) // 3) * 3 + 1
    while (y, m) <= (end.year, end.month):
        first = dt.date(y, m, 1)
        m2 = m + 2
        last = (dt.date(y + (m2 >= 12), (m2 % 12) + 1, 1) - dt.timedelta(days=1))
        yield max(first, start), min(last, end)
        y, m = y + (m + 3 > 12), ((m + 2) % 12) + 1


def fetch_range(start: dt.date, end: dt.date, *, force: bool = False, log=print) -> int:
    C.ensure_dirs()
    n = 0
    for a, b in _quarters(start, end):
        p = C.RAW_DISP / f"twse_{a:%Y-%m}.json.gz"
        if p.exists() and not force:
            continue
        j = get_json(TWSE_URL.format(s=f"{a:%Y%m%d}", e=f"{b:%Y%m%d}"), expect_keys=("stat",))
        data = j.get("data") or []
        recs = rows_to_records(j.get("fields", []), data, _COLS) if data else []
        save_gz_json(p, {"from": a.isoformat(), "to": b.isoformat(), "n_rows": len(recs), "rows": recs})
        n += len(recs)
        polite_sleep()
        log(f"  處置 {a:%Y-%m}~{b:%Y-%m} · {len(recs)} 筆")
    return n


def build_flags() -> pd.DataFrame:
    """展開成逐日旗標 (code, date, disp_announced, reason)。"""
    rows = []
    for p in sorted(C.RAW_DISP.glob("*.json.gz")):
        rows.extend(load_gz_json(p)["rows"])
    if not rows:
        return pd.DataFrame(columns=["code", "date", "disp_announced", "reason"])
    out = []
    for r in rows:
        # '115/09/07～115/09/15' —— 分隔符號是全形波浪號,不是 ASCII 的 ~
        parts = re.split(r"[～~至]", str(r.get("period", "")))
        if len(parts) != 2:
            continue
        try:
            a, b = pd.Timestamp(roc_to_iso(parts[0])), pd.Timestamp(roc_to_iso(parts[1]))
        except ValueError:
            continue
        if b < a or (b - a).days > 60:                 # 明顯解析錯的區間直接丟掉
            continue
        code = str(r["code"]).strip()
        for d in pd.date_range(a, b, freq="D"):
            out.append({"code": code, "date": d, "disp_announced": True,
                        "reason": str(r.get("reason", "")).strip()})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["disp_end_is_scheduled"] = True                  # 見檔頭:公告結束日 ≠ 實際結束日
    return df.drop_duplicates(subset=["code", "date"], keep="first").reset_index(drop=True)
