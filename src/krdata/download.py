"""下載韓股原始資料(只存原樣,整理交給 build)。

1. 股票清單(KIND,韓國交易所公開資訊網,不用登入)
   - 現在上市:KOSPI、KOSDAQ 各一份(一家公司一列,代號是普通股的)
   - 已下市:2000-01-01 到今天下市的公司
   韓國交易所的資料庫(data.krx.co.kr)現在要登入會員才能查,所以不用它。
2. 每檔日 K(Naver 金融 siseJson,論文 Kang (2025) 用的也是 Naver):
   開高低收是還原價,成交量沒有還原;一次就能拿到 2000 年到今天的全部日子。已經下載過的檔案不會重抓。

禮貌:不平行、每次請求之間停一下;回應先檢查形狀(不是預期的格式就丟例外,不存檔)。
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request

from twdata.net import SSL_CTX, UA, FetchError, write_atomic

from . import config as C
from . import parse

KIND_LIST = "https://kind.krx.co.kr/corpgeneral/corpList.do"
KIND_DELISTED = "https://kind.krx.co.kr/investwarn/delcompany.do"
NAVER = "https://api.finance.naver.com/siseJson.naver"
SLEEP_SEC = 0.5
MAX_RETRY = 5


def _get(url: str, params: dict, *, post: bool = False) -> bytes:
    body = urllib.parse.urlencode(params).encode() if post else None
    full = url if post else f"{url}?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for attempt in range(MAX_RETRY):
        if attempt:
            time.sleep(5 * 2 ** attempt + random.uniform(0, 2))
        try:
            req = urllib.request.Request(full, data=body, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
                if r.status != 200:
                    raise FetchError(f"HTTP {r.status}: {full}")
                return r.read()
        except (urllib.error.URLError, TimeoutError, FetchError) as e:
            last = e
    raise FetchError(f"重試 {MAX_RETRY} 次仍失敗: {full}\n  最後一次: {type(last).__name__}: {last}")


def fetch_listings(today: dt.date, log=print) -> None:
    """下載三份清單,先解析一次確認格式對了才存檔。"""
    C.ensure_dirs()
    for mkt, label in (("stockMkt", "KOSPI"), ("kosdaqMkt", "KOSDAQ")):
        raw = _get(KIND_LIST, {"method": "download", "searchType": "13", "marketType": mkt})
        n = len(parse.kind_listed(raw.decode("euc-kr", errors="replace"), label))
        write_atomic(C.RAW_KIND / f"listed_{label}.html", raw)
        log(f"  上市 {label}:{n:,} 家")
        time.sleep(1)
    form = {"method": "searchDelCompanySub", "currentPageSize": "5000", "pageIndex": "1", "orderMode": "1",
            "orderStat": "D", "searchMode": "", "searchCodeType": "", "searchCorpName": "", "marketType": "",
            "repIsuSrtCd": "", "fromDate": C.START, "toDate": today.isoformat()}
    raw = _get(KIND_DELISTED, form, post=True)
    n = len(parse.kind_delisted(raw.decode("utf-8", errors="replace")))
    write_atomic(C.RAW_KIND / "delisted.html", raw)
    log(f"  下市({C.START} ~ {today}):{n:,} 家(含 KONEX)")
    _write_meta({"listings_downloaded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")})


def codes_to_fetch() -> list[str]:
    listed = [parse.kind_listed((C.RAW_KIND / f"listed_{m}.html").read_bytes().decode("euc-kr", errors="replace"), m)
              for m in C.KEEP_MARKETS]
    gone = parse.kind_delisted((C.RAW_KIND / "delisted.html").read_bytes().decode("utf-8", errors="replace"))
    codes = {c for df in listed for c in df["code"]} | set(gone.loc[gone["market"].isin(C.KEEP_MARKETS), "code"])
    return sorted(codes) + list(C.INDEXES)


def fetch_prices(today: dt.date, *, force: bool = False, log=print) -> None:
    C.ensure_dirs()
    codes = codes_to_fetch()
    todo = [c for c in codes if force or not (C.RAW_NAVER / f"{c}.txt.gz").exists()]
    log(f"  個股+指數 {len(codes):,} 個,要下載 {len(todo):,} 個")
    end = today.strftime("%Y%m%d")
    for i, code in enumerate(todo, 1):
        raw = _get(NAVER, {"symbol": code, "requestType": "1", "startTime": C.START.replace("-", ""),
                           "endTime": end, "timeframe": "day"})
        text = raw.decode("utf-8", errors="replace")
        # 不是日 K 的回應(錯誤頁、被擋)就不存。沒有資料的代號(多半是 2000–2005 年下市的)只回一行標題,
        # 而且那一行是 EUC-KR 編碼,兩種都要認
        if "날짜" not in text[:300] and "날짜".encode("euc-kr") not in raw[:300]:
            raise FetchError(f"{code}:Naver 回應不是日 K 格式,開頭 {text[:120]!r}")
        parse.naver_daily(text, code)                   # 解析得動才存
        write_atomic(C.RAW_NAVER / f"{code}.txt.gz", gzip.compress(raw))
        if i % 200 == 0 or i == len(todo):
            log(f"  {i:,}/{len(todo):,}  {dt.datetime.now():%H:%M:%S}")
        time.sleep(SLEEP_SEC + random.uniform(0, 0.3))
    _write_meta({"prices_requested_until": today.isoformat(),
                 "prices_downloaded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")})


def _write_meta(update: dict) -> None:
    p = C.META / "download.json"
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    meta.update(update)
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
