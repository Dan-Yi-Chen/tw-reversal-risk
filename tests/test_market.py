"""外部市場資料:清理規則、時間對齊(usable_from)、market_asof、doctor 檢查、交叉比對。不連網。"""
from __future__ import annotations

import pandas as pd
import pytest

from twdata import config as C
from twdata import market, quality, schema
from twdata.load import market_asof
from twdata.net import save_gz_json

DAYS = pd.bdate_range("2026-03-02", "2026-03-13")            # 兩週的週一~週五
START, END = "2026-03-01", "2026-03-31"


def _blob(name, fmt, payload, source_id=""):
    return {"series": name, "source": fmt, "source_id": source_id, "format": fmt,
            "start": START, "end": END, "origin": "test", "fetched_at": "test", "payload": payload}


def _records_tw(base):
    return [{"date": str(d.date()), "open": base + i, "max": base + i + 2, "min": base + i - 2, "close": base + i + 1}
            for i, d in enumerate(DAYS)]


def _records_us(base, days=DAYS):
    return [{"date": str(d.date()), "Open": base + i, "High": base + i + 2, "Low": base + i - 2, "Close": base + i + 1}
            for i, d in enumerate(days)]


def _fred(sid, values):
    return f"observation_date,{sid}\n" + "".join(f"{d.date()},{v}\n" for d, v in values)


def _naver(base):
    head = "\n [['날짜', '시가', '고가', '저가', '종가', '거래량', '외국인소진율'],\n"
    rows = "".join(f'["{d:%Y%m%d}", {base + i}, {base + i + 2}, {base + i - 2}, {base + i + 1}, 1000, 0.0],\n'
                   for i, d in enumerate(DAYS))
    return head + rows + "]"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_MARKET", tmp_path / "raw" / "market")
    monkeypatch.setattr(C, "META", tmp_path / "_meta")
    monkeypatch.setattr(C, "TIDY", tmp_path / "tidy")
    (tmp_path / "tidy").mkdir()
    raw = C.RAW_MARKET
    raw.mkdir(parents=True)

    def put(name, fmt, payload, sid=""):
        save_gz_json(raw / f"{name}.json.gz", _blob(name, fmt, payload, sid))

    for n, b in (("TAIEX", 20000), ("TPEX", 250)):
        put(n, "finmind_tw", _records_tw(b))
    for n, b in (("KOSPI", 2500), ("KOSDAQ", 800)):
        put(n, "naver", _naver(b), n)
    for n, b in (("SP500", 6000), ("NASDAQ", 20000), ("SOX", 5000)):
        put(n, "finmind_us", _records_us(b))
    vix = "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(f"{d:%m/%d/%Y},20,22,19,21\n" for d in DAYS)
    put("VIX", "cboe", vix)
    put("GOLD", "finmind_us", _records_us(300), "GLD")
    wti = [(d, "." if i == 3 else (-5.5 if i == 4 else 60 + i)) for i, d in enumerate(DAYS)]
    put("WTI", "fred", _fred("DCOILWTICO", wti), "DCOILWTICO")
    for n, sid, b in (("BRENT", "DCOILBRENTEU", 65), ("USDTWD", "DEXTAUS", 32), ("UST10Y", "DGS10", 4.2)):
        put(n, "fred", _fred(sid, [(d, b) for d in DAYS]), sid)
    return tmp_path


def test_build_rules(home):
    mk = schema.validate(market.build_market(log=lambda *a: None), schema.MARKET)
    assert set(mk["series"]) == set(market.BY_NAME)
    assert not mk.duplicated(["series", "date"]).any()
    # 台股、韓股當天可用;美國收盤的序列隔天才可用
    lag = (mk["usable_from"] - mk["date"]).dt.days
    assert (lag[mk["series"].isin(["TAIEX", "TPEX", "KOSPI", "KOSDAQ"])] == 0).all()
    assert (lag[mk["series"].isin(["SP500", "VIX", "GOLD", "WTI", "USDTWD", "UST10Y"])] == 1).all()
    wti = mk[mk["series"] == "WTI"].set_index("date")["close"]
    assert DAYS[3] not in wti.index                          # FRED 的 "." = 那天沒有值,不是 0
    assert wti.loc[DAYS[4]] == -5.5                           # WTI 負價是真的,要留著
    assert mk.loc[mk["series"] == "WTI", "open"].isna().all()  # 只有收盤的序列,開高低是空值


def test_intraday_quotes_rejected(home):
    """混了盤中報價的序列(FinMind GoldPrice 2018 起每 5 分鐘一筆)不能當日資料用。"""
    rec = _records_us(300)
    rec.append({"date": f"{DAYS[-1].date()} 13:05:00", "Open": 1, "High": 1, "Low": 1, "Close": 301})
    save_gz_json(C.RAW_MARKET / "GOLD.json.gz", _blob("GOLD", "finmind_us", rec, "GLD"))
    with pytest.raises(ValueError, match="不是日資料"):
        market.build_market(log=lambda *a: None)


def test_build_rejects_bad_rows(home):
    bad = _records_us(6000)
    bad[2]["Close"] = 0
    save_gz_json(C.RAW_MARKET / "SP500.json.gz", _blob("SP500", "finmind_us", bad))
    with pytest.raises(ValueError, match="≤ 0"):
        market.build_market(log=lambda *a: None)
    dup = _records_us(6000) + _records_us(6000)[:1]
    save_gz_json(C.RAW_MARKET / "SP500.json.gz", _blob("SP500", "finmind_us", dup))
    with pytest.raises(ValueError, match="兩筆"):
        market.build_market(log=lambda *a: None)


def test_broken_ohlc_keeps_close(home):
    rec = _records_us(5000)
    rec[1]["High"] = rec[1]["Close"] - 50                    # 最高價比收盤還低:開高低不可信
    save_gz_json(C.RAW_MARKET / "SOX.json.gz", _blob("SOX", "finmind_us", rec))
    mk = market.build_market(log=lambda *a: None)
    row = mk[(mk["series"] == "SOX") & (mk["date"] == DAYS[1])].iloc[0]
    assert pd.isna(row["high"]) and pd.isna(row["open"]) and row["close"] == rec[1]["Close"]


def test_market_asof_uses_usable_from(home):
    mk = market.build_market(log=lambda *a: None)
    mk.to_parquet(C.TIDY / "market.parquet", index=False)
    mon = pd.Timestamp("2026-03-09")                          # 第二週的週一
    ctx = market_asof([mon, pd.Timestamp("2026-04-30")], ["SP500", "TAIEX"])
    sp = mk[mk["series"] == "SP500"].set_index("date")["close"]
    tw = mk[mk["series"] == "TAIEX"].set_index("date")["close"]
    assert ctx.loc[mon, "SP500"] == sp.loc[pd.Timestamp("2026-03-06")]   # 美國上週五,不是當天
    assert ctx.loc[mon, "TAIEX"] == tw.loc[mon]                          # 台股當天
    assert ctx.loc[pd.Timestamp("2026-04-30")].isna().all()              # 停超過 10 天 → 空值,不拿舊值充數


def test_doctor_market_check(home):
    mk = market.build_market(log=lambda *a: None)
    px = pd.DataFrame({"date": DAYS, "code": "2330"})
    assert quality.check_market(px, mk)["status"] == quality.OK
    assert quality.check_market(px, None)["status"] == quality.OK          # 舊版資料包沒有這張表
    px_typhoon = px[px["date"] != DAYS[5]]                                   # 價格表少一天(例如颱風假)
    r = quality.check_market(px_typhoon, mk)
    assert r["status"] == quality.FAIL and "TAIEX" in r["msg"]
    shifted = mk.copy()
    shifted.loc[shifted["series"] == "VIX", "usable_from"] = shifted["date"]  # 美國的值當天就用 = 前視
    assert "usable_from" in quality.check_market(px, shifted)["msg"]


def test_cross_check(home):
    alt = "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(
        f"{d:%m/%d/%Y},20,22,19,{21.05 if i == 2 else 21}\n" for i, d in enumerate(DAYS))
    save_gz_json(market._raw_path("VIX", "fred", "VIXCLS"), _blob("VIX", "cboe", alt, "VIXCLS"))
    mk = market.build_market(log=lambda *a: None)
    res = market.cross_check(mk, log=lambda *a: None)
    r = res["VIX vs fred:VIXCLS"]
    assert r["common_days"] == len(DAYS) and r["days_over_tol"] == 1 and r["worst"][0]["date"] == str(DAYS[2].date())
    assert (C.META / "market_cross_check.json").exists()
