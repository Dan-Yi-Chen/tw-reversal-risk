"""資料分享與指紋的測試。

指紋是三個人對齊資料的唯一依據 ——「結果對不起來先比指紋」這個約定能不能成立,
取決於指紋是否**對任何一格的改動都敏感**,同時**對檔案位元組層級的差異不敏感**。
兩個方向都要測。
"""
from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from twdata import config as C
from twdata import share


def _write_tidy(d, close_2330=2385.0):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": pd.to_datetime(["2026-09-14", "2026-09-15", "2026-09-15"]),
        "code": ["2330", "2330", "2317"],
        "close": [2380.0, close_2330, 230.5],
        "volume_shares": pd.array([21520958, 15215752, 20000000], dtype="Int64"),
    }).to_parquet(d / "prices_2026.parquet", index=False)
    pd.DataFrame({"code": ["2330", "2317"], "is_common_stock": [True, True]}) \
        .to_parquet(d / "universe.parquet", index=False)


@pytest.fixture
def tidy(tmp_path, monkeypatch):
    d = tmp_path / "home" / "tidy"
    _write_tidy(d)
    monkeypatch.setattr(C, "TIDY", d)
    return d


def test_fingerprint_is_deterministic(tidy):
    assert share.fingerprint() == share.fingerprint()


def test_fingerprint_detects_single_cell_change(tidy, tmp_path):
    """改一格收盤價,指紋就要變 —— 不然「比指紋」抓不到資料差異。"""
    before = share.fingerprint()
    other = tmp_path / "other" / "tidy"
    _write_tidy(other, close_2330=2385.5)          # 只差 0.5 元
    assert share.fingerprint(other) != before


def test_fingerprint_ignores_file_bytes(tidy, tmp_path):
    """同樣的資料重新寫一次檔,指紋不可以變。

    parquet 可能在中繼資料裡寫入建立時間,位元組會不同 —— 但資料一樣就該是同一份。
    否則組員自己重建一次就會跟大家對不上,指紋就失去意義。
    """
    before = share.fingerprint()
    again = tmp_path / "rebuilt" / "tidy"
    _write_tidy(again)
    assert share.fingerprint(again) == before


def test_package_import_round_trip(tidy, tmp_path, monkeypatch):
    """打包 → 在「另一台電腦」匯入 → 指紋必須一樣。這就是組員實際會走的路徑。"""
    fp = share.fingerprint()
    z = share.package(tmp_path / "pkg.zip", log=lambda *a, **k: None)

    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    got = share.import_package(z, log=lambda *a, **k: None)
    assert got == fp


def test_default_name_has_range_and_fingerprint(tidy):
    """預設檔名 = 起訖日 + 指紋,組員看檔名就能對指紋。"""
    sig = share.signatures()
    fp = share.fingerprint()
    assert share.default_name(sig, fp) == f"twdata_tidy_2026-09-14_2026-09-15_{fp}.zip"


def test_package_never_overwrites_different_data(tidy, tmp_path, monkeypatch):
    """🔴 最後一天一樣、內容不一樣的兩份資料,預設檔名不可以相同。

    早期版本檔名只帶最後一天:2019 回補後的新資料包跟舊的五年版同名,
    新的直接蓋掉舊的,組員手上兩個同名檔案內容卻不同。
    """
    monkeypatch.setattr(C, "REPO_ROOT", tmp_path / "repo")          # 預設輸出在 repo 的上一層
    quiet = lambda *a, **k: None                                      # noqa: E731
    a = share.package(log=quiet)
    _write_tidy(tidy, close_2330=2385.5)                              # 同樣的日期範圍,改一格
    b = share.package(log=quiet)
    assert a != b and a.exists() and b.exists()
    assert a.parent == b.parent == tmp_path


def test_import_refuses_to_overwrite_without_force(tidy, tmp_path):
    z = share.package(tmp_path / "pkg.zip", log=lambda *a, **k: None)
    with pytest.raises(FileExistsError):
        share.import_package(z, log=lambda *a, **k: None)      # tidy 已經有資料


def test_fingerprint_mismatch_names_old_code_as_a_cause(tidy, tmp_path, monkeypatch):
    """指紋不符時,錯誤訊息要講「程式太舊」這個成因,不能只叫人重新下載。

    指紋的算法跟著程式走:資料包用新程式打包、組員還沒 git pull 的話,
    檔案完好但指紋就是對不上 —— 只說「重新下載」會讓人白忙。
    """
    import json
    z = share.package(tmp_path / "pkg.zip", log=lambda *a, **k: None)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == share.MANIFEST:
                m = json.loads(data.decode("utf-8"))
                m["fingerprint"] = "000000000000"                 # 模擬「用不同版本的程式打包」
                data = json.dumps(m).encode("utf-8")
            dst.writestr(name, data)
    monkeypatch.setattr(C, "TIDY", tmp_path / "teammate" / "tidy")
    with pytest.raises(RuntimeError, match="git pull"):
        share.import_package(bad, log=lambda *a, **k: None)


def test_import_rejects_foreign_zip(tidy, tmp_path):
    """不是 twdata package 產生的 zip 要拒絕,不可以把隨便一個 zip 解壓進資料夾。"""
    z = tmp_path / "random.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("hello.txt", "not a data package")
    with pytest.raises(ValueError, match="MANIFEST"):
        share.import_package(z, force=True, log=lambda *a, **k: None)
