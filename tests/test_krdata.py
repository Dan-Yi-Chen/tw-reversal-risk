"""韓股資料(krdata)的測試:解析、停牌列、代號分類、整條流程(假的原始檔 → build → check → 打包 → 匯入)。不連網。"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from krdata import build as B
from krdata import config as C
from krdata import load_kr_prices, parse, quality, share

NAVER = """ [['날짜', '시가', '고가', '저가', '종가', '거래량', '외국인소진율'],
\t\t
["20180427", 53380, 53639, 52440, 53000, 606216, 52.06],
\t\t
["20180430", 0, 0, 0, 53000, 0, 52.06],
\t\t
["20180504", 53000, 53900, 51800, 51900, 39565391, 52.79],
\t\t
["20180508", 52600, 53200, 51900, 52600, 23104720, ]
]
"""


def _listed_html(rows):
    head = "<tr><th>회사명</th><th>시장구분</th><th>종목코드</th><th>업종</th><th>주요제품</th><th>상장일</th></tr>"
    body = "".join(f"<tr><td>{n}</td><td>{m}</td><td>{c}</td><td>업종</td><td>{p}</td><td>{d}</td></tr>"
                   for n, m, c, p, d in rows)
    return f"<html><table>{head}{body}</table></html>"


def _delisted_html(rows, total=None):
    body = "".join(f"<tr><td class='first txc'>{i}</td><td><img src='x' alt='{m}'> <a id=\"companysum\" href=\"#\" "
                   f"onclick=\"companysummary_open('{cc}'); return false;\" title='{n}'> {n}</a></td>"
                   f"<td class='txc'>{d}</td><td>사유</td><td></td></tr>" for i, (n, m, cc, d) in enumerate(rows, 1))
    return (f"<table><tr><th>번호</th><th>회사명</th><th>폐지일자</th><th>폐지사유</th></tr>{body}</table>"
            f"<div class='info'>전체 <em>{total if total is not None else len(rows)}</em>건</div>")


def test_parse_naver_keeps_halted_rows_as_zeros():
    df = parse.naver_daily(NAVER, "005930")
    assert list(df.columns) == ["code", *parse.NAVER_COLS] and len(df) == 4
    assert np.isnan(df.loc[3, "foreign_ratio"]) and df.loc[3, "close"] == 52600     # 早期有些列外資比例是空的
    assert df.loc[1, ["open", "high", "low"]].tolist() == [0, 0, 0] and df.loc[1, "close"] == 53000
    clean, _ = B.clean_prices(df)                              # 沒給交易日曆:只處理停牌列
    assert clean.loc[1, ["open", "high", "low"]].isna().all() and bool(clean.loc[1, "halted"])
    assert clean.loc[1, "close"] == 53000 and not clean.loc[[0, 2, 3], "halted"].any()


def test_clean_prices_fixes_calendar_rounding_and_cuts_segments():
    days = pd.bdate_range("2020-01-02", periods=8)
    c = [100.0, 101, 102, 103, 1030, 1035, 1040, 1045]               # 第 4 天跳 10 倍(沒還原到的減資)
    px = pd.DataFrame({"code": "000100", "date": days, "open": c, "high": [x * 1.01 for x in c],
                       "low": [x * 0.99 for x in c], "close": c, "volume": 1000.0, "foreign_ratio": 0.0})
    px.loc[1, "high"] = 100.5                                         # 收盤 101 比最高 100.5 高 0.5%:四捨五入
    px.loc[2, "open"] = 150.0                                         # 開盤 150 遠超過最高:錯值
    holiday = px.iloc[[0]].assign(date=pd.Timestamp("2020-01-01"), close=1.0)  # 假日的假列
    late = px.iloc[[7]].assign(date=pd.Timestamp("2020-03-02"))       # 隔了 40 天才又有資料
    raw = pd.concat([holiday, px, late], ignore_index=True)
    out, fixed = B.clean_prices(raw, calendar=set(days) | {pd.Timestamp("2020-03-02")}, markets={"000100": "KOSPI"})
    assert fixed["not_trading_day"] == 1 and len(out) == 9
    assert out.loc[1, "high"] == 101 and bool(out.loc[1, "ohlc_fixed"])
    assert out.loc[2, ["open", "high", "low"]].isna().all() and out.loc[2, "close"] == 102
    assert fixed["ohlc_rounding"] == 1 and fixed["ohlc_bad"] == 1
    assert out["segment"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]     # 跳 10 倍那天、隔 40 天那天各切一刀
    assert fixed["cut_price_jump"] == 1 and fixed["cut_gap"] == 1


def test_parse_kind_lists():
    lst = parse.kind_listed(_listed_html([("삼성전자", "유가증권", "005930", "반도체", "1975-06-11")]), "KOSPI")
    assert lst.iloc[0].to_dict() == {"code": "005930", "name": "삼성전자", "market": "KOSPI", "list_date": "1975-06-11",
                                     "sector": "업종", "product": "반도체"}
    gone = parse.kind_delisted(_delisted_html([("웅진에너지", "코스닥", "10313", "2020-06-09"),
                                               ("가나", "코넥스", "18198", "2015-04-15")]))
    assert gone["code"].tolist() == ["103130", "181980"] and gone["market"].tolist() == ["KOSDAQ", "KONEX"]
    with pytest.raises(ValueError, match="只解析到"):
        parse.kind_delisted(_delisted_html([("가나", "코스닥", "11111", "2020-01-01")], total=2))


def test_classify_transfer_reuse_and_delisted_checks():
    listed = pd.DataFrame([
        {"code": "000010", "name": "옮김", "market": "KOSPI", "list_date": "2024-01-02", "sector": "", "product": ""},
        {"code": "000020", "name": "새회사", "market": "KOSDAQ", "list_date": "2022-01-03", "sector": "", "product": ""},
        {"code": "000030", "name": "가나스팩", "market": "KOSDAQ", "list_date": "2023-01-02", "sector": "", "product": "기업인수목적"}])
    gone = pd.DataFrame([
        {"code": "000010", "company_code": "00001", "name": "옮김", "market": "KOSDAQ", "delist_date": "2024-01-02", "delist_reason": "이전상장"},
        {"code": "000020", "company_code": "00002", "name": "옛회사", "market": "KOSDAQ", "delist_date": "2015-05-01", "delist_reason": "x"},
        {"code": "000040", "company_code": "00004", "name": "정상", "market": "KOSPI", "delist_date": "2020-06-09", "delist_reason": "x"},
        {"code": "000050", "company_code": "00005", "name": "멀다", "market": "KOSPI", "delist_date": "2020-06-09", "delist_reason": "x"},
        {"code": "000060", "company_code": "00006", "name": "없음", "market": "KOSDAQ", "delist_date": "2020-06-09", "delist_reason": "x"},
        {"code": "000070", "company_code": "00007", "name": "코넥스", "market": "KONEX", "delist_date": "2020-06-09", "delist_reason": "x"}])
    span = pd.DataFrame({"code": ["000010", "000020", "000030", "000040", "000050"],
                         "n_rows": [500, 300, 100, 900, 900],
                         "first_date": pd.to_datetime(["2015-01-02", "2022-01-03", "2023-01-02", "2010-01-04", "2010-01-04"]),
                         "last_date": pd.to_datetime(["2026-10-27", "2026-10-27", "2026-10-27", "2020-05-29", "2019-01-02"])})
    sec = B.classify(listed, gone, span).set_index("code")
    assert sec.loc["000010", "moved_from"] == "KOSDAQ" and sec.loc["000010", "note"] == ""     # 轉市場,一直在交易
    assert pd.isna(sec.loc["000020", "moved_from"]) and "曾被已下市" in sec.loc["000020", "note"]  # 代號重新使用
    assert bool(sec.loc["000030", "is_spac"]) and not bool(sec.loc["000040", "is_spac"])
    assert sec.loc["000040", "check"] == "" and sec.loc["000040", "status"] == "delisted"
    assert "太遠" in sec.loc["000050", "check"] and "沒有資料" in sec.loc["000060", "check"]
    assert "000070" not in sec.index                            # KONEX 不收


def test_price_limits():
    d = pd.Series(pd.to_datetime(["2004-01-05", "2004-01-05", "2010-01-04", "2016-01-04"]))
    m = pd.Series(["KOSDAQ", "KOSPI", "KOSDAQ", "KOSPI"])
    assert quality.price_limit(d, m).tolist() == [0.12, 0.15, 0.15, 0.30]


def _naver_text(dates, closes, halt_at=()):
    rows = []
    for i, (d, c) in enumerate(zip(dates, closes)):
        o, h, low, v = (0, 0, 0, 0) if i in halt_at else (c, round(c * 1.02), round(c * 0.98), 1000 + i)
        rows.append(f'["{d:%Y%m%d}", {o}, {h}, {low}, {c}, {v}, 0.0]')
    return "[['날짜', '시가', '고가', '저가', '종가', '거래량', '외국인소진율'],\n" + ",\n".join(rows) + "\n]"


@pytest.fixture
def kr_home(tmp_path, monkeypatch):
    home = tmp_path / "kr"
    for k, v in {"HOME": home, "RAW": home / "raw", "RAW_KIND": home / "raw" / "kind", "RAW_NAVER": home / "raw" / "naver",
                 "TIDY": home / "tidy", "META": home / "_meta"}.items():
        monkeypatch.setattr(C, k, v)
    C.ensure_dirs()
    days = pd.bdate_range("2019-01-02", periods=300)
    rng = np.random.default_rng(0)
    (C.RAW_KIND / "listed_KOSPI.html").write_bytes(
        _listed_html([("하나", "유가증권", "000100", "x", "2000-01-04")]).encode("euc-kr"))
    (C.RAW_KIND / "listed_KOSDAQ.html").write_bytes(
        _listed_html([("둘스팩", "코스닥", "000200", "기업인수목적", "2019-01-02")]).encode("euc-kr"))
    (C.RAW_KIND / "delisted.html").write_bytes(
        _delisted_html([("셋", "코스닥", "00030", f"{days[250]:%Y-%m-%d}")]).encode("utf-8"))
    series = {"000100": (days, None), "000200": (days, None), "000300": (days[:248], None),
              "KOSPI": (days, None), "KOSDAQ": (days, None)}
    for code, (ds, _) in series.items():
        closes = np.round(2000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ds))))).astype(int)
        text = _naver_text(ds, closes, halt_at=(100, 101) if code == "000100" else ())
        (C.RAW_NAVER / f"{code}.txt.gz").write_bytes(gzip.compress(text.encode("utf-8")))
    return home


def test_end_to_end_build_check_package_import(kr_home, tmp_path, monkeypatch):
    summary = B.build(log=lambda *a: None)
    assert summary["prices_codes"] == 3 and summary["excluded"] == {}
    px = pd.read_parquet(C.TIDY / "prices.parquet")
    assert px["halted"].sum() == 2 and px.loc[px["halted"].astype(bool), ["open", "high", "low"]].isna().all().all()
    res = {r["check"]: r["level"] for r in quality.run(log=lambda *a: None)}
    assert "FAIL" not in res.values()
    k = load_kr_prices()
    assert set(k["code"]) == {"000100", "000300"}               # SPAC 預設去掉;價格接得起來,沒有切段
    assert {"adj_open", "adj_close", "volume_shares", "turnover_twd"} <= set(k.columns)
    assert set(load_kr_prices(drop_spac=False)["code"]) == {"000100", "000200", "000300"}

    fp = share.fingerprint()
    z = share.package(tmp_path / "kr.zip", log=lambda *a: None)
    other = tmp_path / "other"
    monkeypatch.setattr(C, "TIDY", other / "tidy")
    monkeypatch.setattr(C, "META", other / "_meta")
    assert share.import_package(z, log=lambda *a: None) == fp
    assert (other / "_meta" / "build.json").exists()           # build 修了什麼跟著資料包走,check 才印得出來
    assert share.fingerprint() == fp
    with pytest.raises(FileExistsError):
        share.import_package(z, log=lambda *a: None)             # 已經有資料要 --force
