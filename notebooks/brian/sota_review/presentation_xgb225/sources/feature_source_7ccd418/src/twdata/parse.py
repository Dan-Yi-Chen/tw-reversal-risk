"""把交易所回傳的字串轉成數字 —— 每一個函式都對應一個真的會咬人的格式怪癖。

交易所的 JSON 全部是**字串**,而且各種缺值寫法混用。這裡集中處理,
不要在各個模組裡各自 `float(x.replace(",",""))`,那樣一定會有地方漏掉。
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

# 缺值的各種寫法(實際出現過的)
_NULLS = {"", "-", "--", "---", "N/A", "n/a", "null", "None", "除權息", "停止交易"}
_TAG_RE = re.compile(r"<[^>]*>")


def clean_field_name(s: str) -> str:
    """欄名正規化。

    🔴 櫃買的欄名帶前後空白,而且有一個還夾了 HTML:`'成交股數  '`、`' 成交金額(元)'`、
    `'最後買量<br>(張數)'`。直接拿原字串當 key 會對不上,而且錯得很安靜。
    """
    s = _TAG_RE.sub("", str(s))
    s = unicodedata.normalize("NFKC", s)
    return s.replace("　", " ").strip()


def to_float(x) -> float:
    """'30,253,882' → 30253882.0;'--' → nan。

    ⚠️ 不要用 `float(x)` 直接轉 —— 千分位逗號會丟 ValueError,
    而缺值寫法有五六種,漏掉任何一種就會在半夜跑批次時炸掉。
    """
    if x is None:
        return float("nan")
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = _TAG_RE.sub("", str(x))
    s = unicodedata.normalize("NFKC", s).replace(",", "").replace("+", "").strip()
    if s in _NULLS:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def to_int(x) -> "int | None":
    v = to_float(x)
    return None if np.isnan(v) else int(round(v))


def sign_from_updown(cell: str) -> float:
    """漲跌方向。

    🔴 TWSE 的「漲跌(+/-)」欄回的是 **HTML**:`"<p style= color:green>-</p>"`(綠=跌)、
    `'<p style= color:red>+</p>'`(紅=漲)、有時是 `'X'`(除權息)或空字串。
    漲跌的**絕對值**在另一欄(漲跌價差),所以要把方向從這一欄挖出來再相乘。
    回傳 +1 / -1 / nan。
    """
    s = _TAG_RE.sub("", str(cell or "")).strip()
    if "+" in s:
        return 1.0
    if "-" in s or "−" in s:
        return -1.0
    return float("nan")


def roc_to_iso(s: str) -> str:
    """民國日期 '115/09/15' → '2026-09-15'。也吃 '115年09月15日' 和櫃買減資表的 '1080102'。"""
    digits = re.findall(r"\d+", str(s))
    if len(digits) == 1 and len(digits[0]) in (6, 7):
        digits = [digits[0][:-4], digits[0][-4:-2], digits[0][-2:]]
    if len(digits) < 3:
        raise ValueError(f"看不懂的民國日期: {s!r}")
    y, m, d = int(digits[0]), int(digits[1]), int(digits[2])
    return f"{y + 1911:04d}-{m:02d}-{d:02d}"


def rows_to_records(fields: list[str], data: list[list], wanted: dict[str, str]) -> list[dict]:
    """用**欄名**把列轉成 dict,不是用位置。

    🔴 一定要用欄名對應:TWSE 的欄序是 開/高/低/收,櫃買是 **收**/漲跌/開/高/低 ——
    兩邊順序不同。任何 `row[5]` 這種寫法搬到另一個來源就會靜默錯位,
    而錯位的價格看起來完全正常(還是合理的數字),回測跑完才會發現。

    wanted: {清理後的欄名: 輸出欄名}
    """
    idx = {clean_field_name(f): i for i, f in enumerate(fields)}
    missing = [k for k in wanted if k not in idx]
    if missing:
        raise KeyError(f"來源缺少欄位 {missing};實際有的是 {sorted(idx)}")
    out = []
    for row in data:
        rec = {}
        for src, dst in wanted.items():
            i = idx[src]
            rec[dst] = row[i] if i < len(row) else None
        out.append(rec)
    return out
