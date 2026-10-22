"""資料分享與指紋的測試。

指紋是三個人對齊資料的唯一依據 ——「結果對不起來先比指紋」這個約定能不能成立,
取決於指紋是否**對任何一格的改動都敏感**,同時**對檔案位元組層級的差異不敏感**。
兩個方向都要測。

匯入則要保證三件事:data/tidy/ 原本的檔案混不進核對、核對不過時 data/tidy/ 一個位元組都不動、
錯誤訊息講對成因(程式太舊要叫人 git pull,不是叫人重新下載)。
"""
from __future__ import annotations

import json
import zipfile

import pandas as pd
import pytest

from twdata import config as C
from twdata import share


def quiet(*a, **k):
    pass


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


def _write_2019(d):
    """多一個年份的表 —— 模擬區間比較長的資料包(2019 年起的那份)。"""
    pd.DataFrame({
        "date": pd.to_datetime(["2019-01-02"]), "code": ["2330"], "close": [225.5],
        "volume_shares": pd.array([32900000], dtype="Int64"),
    }).to_parquet(d / "prices_2019.parquet", index=False)


def _write_listed(d):
    """有可空布林欄(listed)的價格表 —— 指紋的 `flags` 就是從這種欄算出來的。"""
    pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30", "2025-12-31", "2025-12-31"]),
        "code": ["2330", "2330", "6806"],
        "close": [1500.0, 1510.0, 12.3],
        "listed": pd.array([True, True, None], dtype="boolean"),
    }).to_parquet(d / "prices_2025.parquet", index=False)


def _rewrite_manifest(z, out, edit):
    """複製一份資料包,只改 MANIFEST —— 模擬不同版本的程式打包、或前後不一致的資料包。"""
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(out, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == share.MANIFEST:
                m = json.loads(data.decode("utf-8"))
                edit(m)
                data = json.dumps(m, ensure_ascii=False).encode("utf-8")
            dst.writestr(name, data)
    return out


def _state(d):
    """資料夾裡每個檔案的位元組 —— 用來確認失敗的匯入完全沒動到 data/tidy/。"""
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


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
    z = share.package(tmp_path / "pkg.zip", log=lambda *a, **k: None)
    bad = _rewrite_manifest(z, tmp_path / "bad.zip",                 # 模擬「用不同版本的程式打包」
                            lambda m: m.update(fingerprint="000000000000"))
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


def test_manifest_records_signature_version(tidy, tmp_path):
    """MANIFEST 要記簽章格式版本 —— 匯入的人才知道要用哪一版的算法核對。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    with zipfile.ZipFile(z) as f:
        assert json.loads(f.read(share.MANIFEST))["signature_version"] == share.SIG_VERSION


def test_every_signature_key_is_registered(tmp_path):
    """`_table_signature` 產生的鍵都要登記在目前版本的 `_SIG_KEYS`。

    加了新鍵卻忘了登記(和升版),自己打包的資料包匯入時會被誤判成「打包的程式比較新」。
    """
    d = tmp_path / "tidy"
    _write_tidy(d)
    _write_listed(d)
    keys = {k for s in share.signatures(d).values() for k in s}
    assert "flags" in keys and keys <= share._SIG_KEYS[share.SIG_VERSION]


# ---------------------------------------------------------------- 匯入:先核對,再替換

def test_shorter_package_after_longer_one(tidy, tmp_path, monkeypatch):
    """🔴 先匯入區間長的資料包、再匯入短的:上一份留下的年份檔不可以讓匯入失敗。

    早期版本直接解壓蓋到 data/tidy/,不會刪資料包裡沒有的檔案 —— 先匯入 2019 年起那份、
    再匯入 2021 年起的舊版,留下的 prices_2019/2020.parquet 被算進指紋,
    **每次匯入都失敗、重新下載也沒用**,只有把整個專案刪掉才會好。
    """
    short = share.package(tmp_path / "short.zip", log=quiet)
    _write_2019(tidy)
    long = share.package(tmp_path / "long.zip", log=quiet)

    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    share.import_package(long, log=quiet)
    logs = []
    fp = share.import_package(short, force=True, log=logs.append)

    assert fp == share.fingerprint(teammate)
    assert sorted(p.name for p in teammate.iterdir()) == ["prices_2026.parquet", "universe.parquet"]
    [backup] = teammate.parent.glob("tidy_backup_*")
    assert (backup / "prices_2019.parquet").exists()                 # 舊的搬走,不是刪掉
    assert str(backup) in "\n".join(logs)                             # 搬去哪裡要印出來
    assert not list(teammate.parent.glob("tidy_importing_*"))        # 暫存資料夾不留


def test_own_file_in_tidy_does_not_break_reimport(tidy, tmp_path, monkeypatch):
    """🔴 自己存進 data/tidy/ 的檔案,不可以讓之後每次匯入都失敗 —— 也不可以被刪掉。

    匯入照常成功,那個檔案跟著舊資料搬到備份資料夾,而且訊息要點名它,不然會以為檔案不見了。
    """
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    fp = share.import_package(z, log=quiet)
    pd.DataFrame({"code": ["2330"], "my_score": [0.7]}).to_parquet(teammate / "my_features.parquet")

    logs = []
    assert share.import_package(z, force=True, log=logs.append) == fp
    assert not (teammate / "my_features.parquet").exists()
    [backup] = teammate.parent.glob("tidy_backup_*")
    assert (backup / "my_features.parquet").exists()
    out = "\n".join(logs)
    assert str(backup) in out and "my_features.parquet" in out


def test_reimporting_same_package_keeps_no_duplicate_backup(tidy, tmp_path, monkeypatch):
    """同一份重複匯入(run.ps1 -Import 跑兩次)不要每次多留一份一模一樣的備份佔空間。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    share.import_package(z, log=quiet)
    share.import_package(z, force=True, log=quiet)
    # _meta/ 是匯入時記的資料包資訊(給 doctor 判斷新鮮度),不是備份
    assert sorted(p.name for p in teammate.parent.iterdir() if p.name != "_meta") == ["tidy"]


def test_failed_import_leaves_tidy_untouched(tidy, tmp_path):
    """核對不過時,data/tidy/ 一個位元組都不能動 —— 早期版本是先蓋掉檔案,才發現指紋不符。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    _write_tidy(tidy, close_2330=1.0)                  # 本機換成別的資料,才看得出有沒有被蓋掉
    before = _state(tidy)
    bad = _rewrite_manifest(z, tmp_path / "bad.zip", lambda m: m.update(fingerprint="000000000000"))
    with pytest.raises(share.ImportFailed, match="沒有被動到"):
        share.import_package(bad, force=True, log=quiet)
    assert _state(tidy) == before
    assert sorted(p.name for p in tidy.parent.iterdir()) == ["tidy"]     # 沒有留下暫存或備份資料夾


def test_mismatch_lists_each_table(tidy, tmp_path, monkeypatch):
    """指紋不符時要逐表講清楚:哪些表少了、多了、內容不同 —— 不是一句「檔案可能損壞」。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)

    def inconsistent(m):
        m["tables"]["prices_2026.parquet"]["rows"] = 4               # 內容不同
        m["tables"]["prices_2019.parquet"] = {"rows": 1}             # MANIFEST 有、zip 裡沒有
        del m["tables"]["universe.parquet"]                          # zip 裡有、MANIFEST 沒記
        m["fingerprint"] = share._fp_of(m["tables"])
    bad = _rewrite_manifest(z, tmp_path / "bad.zip", inconsistent)
    monkeypatch.setattr(C, "TIDY", tmp_path / "teammate" / "tidy")
    with pytest.raises(share.ImportFailed) as e:
        share.import_package(bad, log=quiet)
    msg = str(e.value)
    assert "少了 1 個表" in msg and "prices_2019.parquet" in msg
    assert "多了 1 個表" in msg and "universe.parquet" in msg
    assert "prices_2026.parquet 內容不同:rows 4 → 3" in msg
    assert "重新下載同一個檔案不會比較好" in msg                    # 檔案通過 CRC,下載沒壞


def test_newer_signature_format_says_git_pull(tidy, tmp_path, monkeypatch):
    """資料包是比本機新的程式打包的(簽章格式比較新):直接講「先 git pull」,不叫人重新下載。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)

    def newer(m):                      # 模擬未來的格式:多一個本機程式還不會算的簽章鍵
        m["signature_version"] = share.SIG_VERSION + 1
        for s in m["tables"].values():
            s["nulls"] = 0
        m["fingerprint"] = share._fp_of(m["tables"])
    bad = _rewrite_manifest(z, tmp_path / "bad.zip", newer)
    monkeypatch.setattr(C, "TIDY", tmp_path / "teammate" / "tidy")
    with pytest.raises(share.ImportFailed) as e:
        share.import_package(bad, log=quiet)
    msg = str(e.value)
    assert "程式版本比打包的人舊" in msg and "git pull" in msg and "nulls" in msg
    assert "重新下載沒有用" in msg


def test_old_code_without_flags_says_git_pull(tmp_path, monkeypatch):
    """🔴 實際發生過的情況:本機程式還沒有 `flags` 簽章(還沒 git pull),資料包卻有可空布林欄。

    檔案完好,但舊程式算不出 flags,指紋永遠對不上。訊息要講「程式版本比打包的人舊 → 先 git pull」;
    說「檔案可能損壞,請重新下載」的話,下載幾次都不會好。
    """
    packer = tmp_path / "packer" / "tidy"
    _write_tidy(packer)
    _write_listed(packer)
    monkeypatch.setattr(C, "TIDY", packer)
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    z = _rewrite_manifest(z, tmp_path / "no_version.zip",            # 早期的 MANIFEST 沒記版本
                          lambda m: m.pop("signature_version"))

    real = share._table_signature                                     # 本機變成「舊程式」
    monkeypatch.setattr(share, "SIG_VERSION", 1)
    monkeypatch.setattr(share, "_SIG_KEYS", {1: share._SIG_KEYS[1]})
    monkeypatch.setattr(share, "_table_signature",
                        lambda p: {k: v for k, v in real(p).items() if k != "flags"})
    monkeypatch.setattr(C, "TIDY", tmp_path / "teammate" / "tidy")
    with pytest.raises(share.ImportFailed) as e:
        share.import_package(z, log=quiet)
    msg = str(e.value)
    assert "程式版本比打包的人舊" in msg and "git pull" in msg and "flags" in msg
    assert "全都對得上" in msg                                        # 舊程式算得出來的部分都一樣


def test_old_format_package_still_imports(tmp_path, monkeypatch):
    """舊程式打包的資料包(沒記版本、簽章沒有 flags)要照樣能匯入 —— 用它當時的算法核對。

    同一份有布林欄的資料,舊程式算的指紋跟現在的不一樣;一律用現在的算法核對的話,
    已經發出去的舊資料包就會被誤判成損壞。
    """
    packer = tmp_path / "packer" / "tidy"
    _write_tidy(packer)
    _write_listed(packer)
    monkeypatch.setattr(C, "TIDY", packer)
    z = share.package(tmp_path / "pkg.zip", log=quiet)

    def as_old_code(m):
        m.pop("signature_version")
        for s in m["tables"].values():
            s.pop("flags", None)
        m["fingerprint"] = share._fp_of(m["tables"])
    old = _rewrite_manifest(z, tmp_path / "old.zip", as_old_code)

    teammate = tmp_path / "teammate" / "tidy"
    monkeypatch.setattr(C, "TIDY", teammate)
    logs = []
    fp = share.import_package(old, log=logs.append)
    assert fp == share.fingerprint(teammate) == share.fingerprint(packer)   # 回傳的是現在格式的指紋
    assert "舊版程式打包" in "\n".join(logs)


@pytest.mark.parametrize("damage", ["truncated", "corrupted"])
def test_broken_download_says_download_again(tidy, tmp_path, damage):
    """zip 不完整或損壞,才是真的要「重新下載」—— 解壓時就要抓到,而且 data/tidy/ 不動。"""
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    raw = bytearray(z.read_bytes())
    if damage == "truncated":                       # 下載到一半就斷了
        raw = raw[: len(raw) // 2]
    else:                                           # 改掉第一個檔案壓縮資料中間的一個位元組
        with zipfile.ZipFile(z) as f:
            info = f.infolist()[0]
        h = info.header_offset
        start = h + 30 + int.from_bytes(raw[h + 26:h + 28], "little") \
            + int.from_bytes(raw[h + 28:h + 30], "little")
        raw[start + info.compress_size // 2] ^= 0xFF
    broken = tmp_path / "broken.zip"
    broken.write_bytes(bytes(raw))
    before = _state(tidy)
    with pytest.raises(share.BadPackage, match="重新下載"):
        share.import_package(broken, force=True, log=quiet)
    assert _state(tidy) == before
    assert sorted(p.name for p in tidy.parent.iterdir()) == ["tidy"]


def test_cli_prints_reason_without_traceback(tidy, tmp_path, monkeypatch, capsys):
    """`twdata import-data` 失敗時印出原因與下一步、回傳 1 —— 不要讓 traceback 把說明淹掉。"""
    from twdata import cli
    z = share.package(tmp_path / "pkg.zip", log=quiet)
    bad = _rewrite_manifest(z, tmp_path / "bad.zip", lambda m: m.update(fingerprint="000000000000"))
    monkeypatch.setattr(C, "ensure_dirs", lambda: None)             # 不要在真的 data/ 底下建資料夾
    assert cli.main(["import-data", str(bad), "--force"]) == 1
    out = capsys.readouterr().out
    assert "匯入失敗" in out and "git pull" in out and "Traceback" not in out
