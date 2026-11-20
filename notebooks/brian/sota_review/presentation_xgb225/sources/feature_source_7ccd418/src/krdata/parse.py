"""解析原始檔(KIND 的 HTML 表格、Naver 的日 K 回應)。不連網,download 和 build 都用這裡。"""
from __future__ import annotations

import re

import pandas as pd

from .config import MARKETS

_TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<t[hd][^>]*>(.*?)</t[hd]>", re.S)
_DELISTED = re.compile(r"alt='(유가증권|코스닥|코넥스)'.*?companysummary_open\('([^']+)'\).*?title='([^']*)'", re.S)
_TOTAL = re.compile(r"전체 <em>([\d,]+)</em>건")
_NAVER_ROW = re.compile(r'\["(\d{8})",\s*([^\]]*)\]')
NAVER_COLS = ["date", "open", "high", "low", "close", "volume", "foreign_ratio"]


def _cells(row_html: str) -> list[str]:
    return [re.sub(r"<[^>]+>|\s+", " ", c).strip() for c in _TD.findall(row_html)]


def kind_listed(html: str, market: str) -> pd.DataFrame:
    """KIND 上市公司清單(corpList download,一家公司一列,代號是普通股的)。"""
    rows = _TR.findall(html)
    if not rows:
        raise ValueError("KIND 上市清單裡沒有表格 —— 網頁格式可能改了")
    head = _cells(rows[0])
    need = ["회사명", "종목코드", "상장일", "업종", "주요제품"]
    if any(h not in head for h in need):
        raise ValueError(f"KIND 上市清單的欄位變了:{head}")
    recs = [dict(zip(head, _cells(r))) for r in rows[1:]]
    return pd.DataFrame({"code": [r["종목코드"] for r in recs], "name": [r["회사명"] for r in recs],
                         "market": market, "list_date": [r["상장일"] for r in recs],
                         "sector": [r["업종"] for r in recs], "product": [r["주요제품"] for r in recs]})


def kind_delisted(html: str) -> pd.DataFrame:
    """KIND 下市清單。KIND 給的是 5 碼公司代號;普通股代號 = 公司代號 + "0"(build 再用日期驗證)。"""
    m = _TOTAL.search(html)
    if not m:
        raise ValueError("KIND 下市清單裡找不到總筆數 —— 網頁格式可能改了")
    total = int(m.group(1).replace(",", ""))
    recs = []
    for row in _TR.findall(html)[1:]:
        hit = _DELISTED.search(row)
        if not hit:
            continue
        c = _cells(row)
        recs.append({"code": hit.group(2) + "0", "company_code": hit.group(2), "name": hit.group(3).strip(),
                     "market": MARKETS[hit.group(1)], "delist_date": c[2], "delist_reason": c[3]})
    if len(recs) != total:
        raise ValueError(f"KIND 下市清單應有 {total} 筆,只解析到 {len(recs)} 筆(要分頁或網頁格式改了)")
    return pd.DataFrame(recs, columns=["code", "company_code", "name", "market", "delist_date", "delist_reason"])


def naver_daily(text: str, code: str) -> pd.DataFrame:
    """Naver siseJson 的回應 → code, date, open, high, low, close, volume, foreign_ratio。"""
    # 早期(2002–2003)有些列的外資持股比例是空的:空欄讀成空值
    rows = [(d, *[float(x) if x.strip() else float("nan") for x in rest.split(",")])
            for d, rest in _NAVER_ROW.findall(text)]
    if rows and len(rows[0]) != len(NAVER_COLS):
        raise ValueError(f"{code}:Naver 回應的欄位數是 {len(rows[0])},預期 {len(NAVER_COLS)}")
    df = pd.DataFrame(rows, columns=NAVER_COLS)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df.insert(0, "code", code)
    return df
