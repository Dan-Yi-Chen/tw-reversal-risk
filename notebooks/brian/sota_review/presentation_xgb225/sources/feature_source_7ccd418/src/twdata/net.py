"""HTTP 取得層 —— 憑證、禮貌、重試、以及「不准靜默退回」。

## 三件這裡一定要做對的事

1. **憑證**:證交所與櫃買的憑證缺 Subject Key Identifier,Python 3.13 起預設開啟的
   `VERIFY_X509_STRICT` 會拒絕連線(`CERTIFICATE_VERIFY_FAILED`)。
   解法是**只關掉這一個欄位檢查**,憑證鏈與主機名仍然驗證。
   🔴 不要用 `verify=False` / `_create_unverified_context()` —— 那是把整個 TLS 驗證關掉,
   任何人都能中間人攻擊你,而且會讓你之後看不出真正的憑證問題。

2. **禮貌**:這是政府網站,沒有 API key 也沒有付費方案。逐次請求之間 sleep、不要平行、
   User-Agent 要能認出是誰。被擋掉的話整組人都抓不到資料。

3. **不准靜默退回**:每個回應都要驗證「拿到的是不是我要的東西」。
   ⚠️ 真實踩過的坑:櫃買的舊端點下線後回 HTTP 200 但內容是 404 網頁;
   另一個端點傳錯參數名(`date=` 而不是 `startDate=`)會**無聲忽略**並回傳今天的公告板。
   兩種都不會丟例外,只會讓你拿到看似正常、實際錯誤的資料。
"""
from __future__ import annotations

import gzip
import json
import random
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# 憑證鏈與主機名照驗,只放寬 RFC 5280 的欄位嚴格檢查。
SSL_CTX = ssl.create_default_context()
SSL_CTX.verify_flags &= ~ssl.VERIFY_X509_STRICT

UA = "Mozilla/5.0 (tw-reversal-risk; NCKU data-science coursework; contact via GitHub)"
SLEEP_SEC = 3.0          # 逐次請求間隔。不要調低。
MAX_RETRY = 4


class FetchError(RuntimeError):
    """抓取失敗,或抓到的東西不是預期的形狀。**一定要讓它往上丟,不要吞掉。**"""


def get_bytes(url: str, *, timeout: int = 45) -> bytes:
    """帶重試與退避的 GET。最後一次仍失敗就丟 FetchError。"""
    last: Exception | None = None
    for attempt in range(MAX_RETRY):
        if attempt:
            back = SLEEP_SEC * (2 ** attempt) + random.uniform(0, 1.5)
            time.sleep(back)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
                if r.status != 200:
                    raise FetchError(f"HTTP {r.status}: {url}")
                return r.read()
        except (urllib.error.URLError, TimeoutError, FetchError) as e:
            last = e
    raise FetchError(f"重試 {MAX_RETRY} 次仍失敗: {url}\n  最後一次: {type(last).__name__}: {last}")


def get_json(url: str, *, expect_keys: tuple[str, ...] = (), timeout: int = 45) -> dict[str, Any]:
    """GET 並解析 JSON,同時檢查回應形狀。

    `expect_keys` 是「這個回應一定要有的鍵」。少一個就丟 FetchError ——
    這就是防「端點下線後回 200 + HTML 404 頁」的那道閘門。
    """
    raw = get_bytes(url, timeout=timeout)
    head = raw[:200].lstrip()
    if head.startswith(b"<"):
        raise FetchError(
            f"拿到 HTML 不是 JSON,端點可能已下線或改網址: {url}\n  開頭: {head[:120]!r}")
    try:
        j = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FetchError(f"JSON 解析失敗: {url}\n  {type(e).__name__}: {e}") from e
    missing = [k for k in expect_keys if k not in j]
    if missing:
        raise FetchError(f"回應缺少預期欄位 {missing}(拿到 {list(j)[:10]}): {url}")
    return j


def polite_sleep() -> None:
    time.sleep(SLEEP_SEC + random.uniform(0, 1.0))


def write_atomic(path: Path, data: bytes) -> None:
    """原子寫入:先寫暫存檔再 rename。

    ⚠️ 直接 `open(path,'wb').write()` 在中途 Ctrl-C 或斷電時會留下**半個檔案**,
    而半個 gzip 檔讀起來像壞資料而不是缺資料,除錯時會非常難找。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_gz_json(path: Path, obj: Any) -> None:
    write_atomic(path, gzip.compress(json.dumps(obj, ensure_ascii=False).encode("utf-8")))


def load_gz_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:     # 一律明示 encoding
        return json.load(f)
