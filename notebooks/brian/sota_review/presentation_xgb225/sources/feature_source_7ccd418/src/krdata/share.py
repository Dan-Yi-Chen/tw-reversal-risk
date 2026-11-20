"""韓股資料包:打包、匯入、指紋。做法跟台股的 `twdata package` / `import-data` 一樣(同一套指紋算法):

    krdata package                 # data/kr/tidy/ → krdata_tidy_起始日_結束日_指紋.zip(放在 repo 的上一層)
    krdata import-data 檔案.zip     # 先在暫存資料夾核對指紋,通過才換掉 data/kr/tidy/(原本的搬到備份資料夾,不刪)
    krdata fingerprint             # 三個人要印出一樣的指紋
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path

from twdata import config as TW
from twdata.share import (MANIFEST, SIG_VERSION, ImportFailed, _extract, _fp_of, _read_manifest, _same_files,
                          _swap_in, _unused, _verify, signatures)

from . import config as C


def fingerprint() -> str:
    return _fp_of(signatures(C.TIDY))


def _range(sig: dict) -> tuple[str, str]:
    s = sig.get("prices.parquet", {})
    return s.get("first", "unknown"), s.get("last", "unknown")


def package(out: Path | None = None, log=print) -> Path:
    sig = signatures(C.TIDY)
    fp = _fp_of(sig)
    first, last = _range(sig)
    out = out or (TW.REPO_ROOT.parent / f"krdata_tidy_{first}_{last}_{fp}.zip")
    manifest = {"fingerprint": fp, "signature_version": SIG_VERSION, "data_first_date": first,
                "data_last_date": last, "packaged_at": dt.datetime.now().isoformat(timespec="seconds"),
                "tables": sig, "how_to_import": "krdata import-data <這個 zip>"}
    for key in ("download", "build"):               # 什麼時候抓的、build 修了什麼:匯入時寫回 _meta/,`krdata check` 會印
        meta = C.META / f"{key}.json"
        if meta.exists():
            manifest[key] = json.loads(meta.read_text(encoding="utf-8"))
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(C.TIDY.glob("*.parquet")):
            z.write(p, arcname=p.name)
        z.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(out)
    log(f"  已打包 → {out}  ({out.stat().st_size / 1048576:.1f} MB)")
    log(f"  資料 {first} ~ {last} · 指紋 {fp}")
    return out


def import_package(zip_path: Path, *, force: bool = False, log=print) -> str:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到 {zip_path}")
    manifest = _read_manifest(zip_path)
    if "prices.parquet" not in manifest.get("tables", {}):
        raise ImportFailed(f"{zip_path.name} 不是韓股資料包(裡面沒有 prices.parquet)。台股的資料包用 `twdata import-data`")
    tidy = C.TIDY
    existing = sorted(tidy.glob("*.parquet")) if tidy.is_dir() else []
    if existing and not force:
        raise FileExistsError(f"{tidy} 已經有 {len(existing)} 個檔案。確定要換成這份的話加 --force"
                              f"(原本的會整個搬到 {tidy.parent / 'tidy_backup_<時間>'},不會刪掉)")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tidy.parent.mkdir(parents=True, exist_ok=True)
    staging = _unused(tidy.parent / f"tidy_importing_{stamp}")
    try:
        _extract(zip_path, staging)
        try:
            fp, _ = _verify(zip_path.name, manifest, staging, had_data=bool(existing))
        except ImportFailed as e:                       # 訊息最後一行講的是台股的資料夾,換成韓股的
            raise ImportFailed(str(e).replace(str(TW.TIDY), str(tidy))) from None
        backup = _swap_in(staging, tidy, stamp)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    C.META.mkdir(parents=True, exist_ok=True)
    for key in ("download", "build"):
        if key in manifest:
            (C.META / f"{key}.json").write_text(json.dumps(manifest[key], ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  已匯入 {zip_path.name} → {tidy}")
    log(f"  資料 {manifest.get('data_first_date')} ~ {manifest.get('data_last_date')} · 指紋 {fp} ✅")
    if backup is not None and _same_files(backup, tidy):
        shutil.rmtree(backup, ignore_errors=True)
        log("  原本的資料跟這份一模一樣,沒有另外留備份")
    elif backup is not None:
        log(f"  原本的資料整個搬到 {backup}(沒有刪)")
    return fp
