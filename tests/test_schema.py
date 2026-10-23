"""規格與註冊表的測試 —— 三人協作時,靠機器維持一致性,不要靠自律。"""
from __future__ import annotations

import pathlib

import pandas as pd
import pytest

from twdata import registry, schema


class TestValidate:
    def _good_prices(self):
        return pd.DataFrame({
            "date": pd.to_datetime(["2026-09-15", "2026-09-15"]),
            "code": ["2330", "2317"],
            "market": ["TWSE", "TWSE"],
            "open": [2405.0, 230.0], "high": [2405.0, 231.0],
            "low": [2380.0, 229.0], "close": [2385.0, 230.5],
            "volume_shares": pd.array([15215752, 20000000], dtype="Int64"),
            "turnover_twd": pd.array([36376152215, 4600000000], dtype="Int64"),
            "trades": pd.array([84331, 12000], dtype="Int64"),
            "source": ["finmind", "finmind"],
            "listed": pd.array([True, True], dtype="boolean"),
        })

    def test_good_frame_passes(self):
        df = schema.validate(self._good_prices(), schema.PRICES)
        assert len(df) == 2

    def test_missing_required_column_raises(self):
        df = self._good_prices().drop(columns=["volume_shares"])
        with pytest.raises(schema.SchemaError, match="volume_shares"):
            schema.validate(df, schema.PRICES)

    def test_duplicate_key_raises(self):
        """🔴 (date, code) 重複必須擋下來 —— 合併多來源時最容易出這個錯,
        而重複列會讓後面所有 groupby 與 join 安靜地算錯。"""
        df = pd.concat([self._good_prices().head(1)] * 2, ignore_index=True)
        with pytest.raises(schema.SchemaError, match="重複"):
            schema.validate(df, schema.PRICES)

    def test_dtype_is_coerced_not_rejected(self):
        df = self._good_prices()
        df["close"] = df["close"].astype("object")
        out = schema.validate(df, schema.PRICES)
        assert str(out["close"].dtype) == "float64"

    def test_empty_frame_is_allowed(self):
        """「還沒抓」跟「抓錯」是兩件事,空表不該被當成規格錯誤。"""
        assert schema.validate(pd.DataFrame(), schema.PRICES).empty


class TestUnitsAreInColumnNames:
    def test_volume_column_states_its_unit(self):
        """成交量的欄名一定要帶單位。

        台股最經典的資料事故:成交量在某一天從「股」變成「張」,差 1000 倍,
        數字看起來完全正常,跨越那一天的量能特徵全壞掉,好幾年後才被發現。
        欄名裡寫著單位是最便宜的防線。
        """
        names = [c.name for c in schema.PRICES.columns]
        assert "volume_shares" in names
        assert "volume" not in names          # 沒有單位的裸名不可以存在
        col = next(c for c in schema.PRICES.columns if c.name == "volume_shares")
        assert "股" in col.unit

    def test_money_column_states_currency(self):
        col = next(c for c in schema.PRICES.columns if c.name == "turnover_twd")
        assert col.unit == "元"


class TestRegistry:
    def test_every_source_is_wired(self):
        for s in registry.SOURCES:
            assert callable(s.build), f"{s.name} 的 build 不可呼叫"
            assert s.fetch is None or callable(s.fetch), f"{s.name} 的 fetch 不可呼叫"
            assert s.table.name in schema.ALL_TABLES, f"{s.name} 產生的表沒註冊進 ALL_TABLES"

    def test_names_unique(self):
        names = [s.name for s in registry.SOURCES]
        assert len(names) == len(set(names))

    def test_twse_snapshot_runs_before_finmind(self):
        """🔴 順序不能顛倒。

        FinMind 免費版只能逐檔查,代號清單必須來自證交所的逐日快照(含已下市公司)。
        先跑 FinMind 的話它會退用「今天還在市的股票」,存活者偏誤就整個回來了 ——
        而漏掉的正好是跌到下市的那批,對「下行風險」這個題目是致命的。
        """
        order = {s.name: s.order for s in registry.SOURCES}
        assert order["fetch"] < order["fetch-finmind"]
        assert order["fetch"] < order["margin"]


def test_schema_doc_is_in_sync():
    """docs/SCHEMA.md 必須跟 schema.py 一致(改了規格要跑 `twdata schema`)。

    這條在 CI 也會跑。規格只有一個正本這件事要靠機器維持,靠自律一定會失守。
    """
    p = pathlib.Path(__file__).resolve().parents[1] / "docs" / "SCHEMA.md"
    assert p.exists(), "docs/SCHEMA.md 不存在,跑 `twdata schema`"
    assert p.read_text(encoding="utf-8").strip() == schema.schema_markdown().strip(), \
        "docs/SCHEMA.md 與 schema.py 不一致,跑 `twdata schema` 同步"


def _local_prices(**kw):
    """讀本機 data/ 的價格;沒有資料、或資料是舊版 build 產生的,就跳過。

    這幾個是**資料檢查**,不是程式檢查。🔴 run.sh / run.ps1 是「先跑測試、再匯入新資料包」——
    組員電腦上還是很舊的資料(沒有 listed 欄)時,這裡如果讓測試失敗,腳本就停在第 4 步,
    永遠匯入不了新資料(2026-10-23 真的發生過)。舊資料是等一下要被換掉的東西,不是程式壞了。
    """
    from twdata import load_prices
    try:
        return load_prices(**kw)
    except FileNotFoundError:
        pytest.skip("本機還沒有資料,跳過(CI 不抓資料)")
    except KeyError as e:
        pytest.skip(f"本機資料是舊版 build 產生的,跳過 —— 匯入新的資料包後再跑({e})")


def test_old_local_data_is_skipped_not_failed(tmp_path, monkeypatch):
    """舊版資料(沒有 listed 欄)不可以讓測試失敗,不然組員卡在第 4 步、匯入不了新資料包。"""
    from twdata import config as C
    tidy = tmp_path / "tidy"
    tidy.mkdir()
    pd.DataFrame({"date": pd.to_datetime(["2026-09-22"]), "code": ["2330"], "close": [1500.0]}) \
        .to_parquet(tidy / "prices_2026.parquet", index=False)
    monkeypatch.setattr(C, "TIDY", tidy)
    with pytest.raises(pytest.skip.Exception, match="舊版"):
        _local_prices(adjust=False)


@pytest.mark.data
class TestNonPositivePrices:
    """價格 0 不是價格。

    FinMind 在「當天只有零股成交」的日子會回 OHLC = 0.0(實測一年 40 列)。
    留著 0 的話報酬率會算出 −100%,是會直接汙染整份研究的那種錯,
    而且它長得像正常數字,不會丟例外。
    """

    def test_zero_price_must_not_survive_build(self):
        px = _local_prices(adjust=False, common_only=False)
        cols = ["open", "high", "low", "close"]
        bad = px[(px[cols] <= 0).any(axis=1)]
        assert len(bad) == 0, f"有 {len(bad)} 列價格 ≤0,應該在 build 時轉成缺值"


class TestCodeListCoversBothMarkets:
    """🔴 FinMind 的代號清單必須掃**兩個市場**的逐日快照。

    早期版本只掃 RAW_TWSE,結果上櫃專屬代號(實測 756 檔)從來沒進過清單:
    FinMind 不會抓它們,那些股票只好退回證交所直連那一版,
    而那一版的成交量不含零股。症狀是「上櫃股票量能系統性偏低」而價格完全正常 ——
    純粹用眼睛看永遠發現不了。
    """

    def test_scans_twse_and_tpex(self, tmp_path, monkeypatch):
        from twdata import config as C
        from twdata import finmind_source
        from twdata.net import save_gz_json

        twse, tpex = tmp_path / "twse", tmp_path / "tpex"
        save_gz_json(twse / "2026" / "2026-09-15.json.gz",
                     {"rows": [{"code": "2330"}, {"code": "2317"}]})
        save_gz_json(tpex / "2026" / "2026-09-15.json.gz",
                     {"rows": [{"code": "6488"}, {"code": "8421"}]})
        monkeypatch.setattr(C, "RAW_TWSE", twse)
        monkeypatch.setattr(C, "RAW_TPEX", tpex)

        codes = finmind_source.code_list(log=lambda *a, **k: None)
        assert set(codes) == {"2330", "2317", "6488", "8421"}, \
            "上櫃代號沒被掃進來 —— 會導致整個上櫃市場拿到不同口徑的成交量"


class TestDelistedEtfNotTreatedAsCommonStock:
    """🔴 已下市的 ETF 不可以混進普通股面板。

    下市代號不在名冊裡,拿不到 CFICode,所以早期版本把合成列的
    is_common_stock 寫死成 True —— 結果被清算下市的 ETF(0054)進了普通股面板,
    而且因為它「不在名冊」,任何名冊型的濾網都攔不到它。

    判準:台股 ETF/ETN 一律 `00` 開頭,普通股不會。
    ⚠️ 這條規則只能用在 `00` 前綴上,**不可以擴大成「不在名冊就排除」** ——
    那會把 55 檔真正下市的普通股一起殺掉,也就是存活者偏誤。
    """

    def test_double_zero_prefix_is_etf(self):
        from twdata import finmind_source
        codes = {"0050", "0054", "2330", "6806", "9999"}
        kept = finmind_source._drop_non_common(codes, log=lambda *a, **k: None)
        assert "0050" not in kept and "0054" not in kept, "00 開頭的 ETF 應該排除"
        assert "2330" in kept, "普通股不可以被排除"
        assert "6806" in kept, "已下市的普通股必須保留(否則就是存活者偏誤)"

    @pytest.mark.data
    def test_panel_has_no_etf(self):
        px = _local_prices(adjust=False)
        etf = sorted(c for c in px["code"].unique() if str(c).startswith("00"))
        assert not etf, f"面板裡還有 ETF: {etf}"
