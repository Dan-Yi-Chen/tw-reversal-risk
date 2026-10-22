"""打包與分享資料 —— 讓三個人手上是**同一份**資料。

    twdata package                 # 把 data/tidy/ 打包成 zip(附 MANIFEST.json)
    twdata import-data 檔案.zip     # 組員匯入:先在暫存資料夾核對,通過才換掉 data/tidy/
    twdata fingerprint             # 印出本機資料的指紋

## 為什麼要指紋

組員各自抓資料的話,抓取日期、網路狀況不同就會有微小差異。
到時候 A 的模型 AUC 0.68、B 的 0.66,**你們分不清是模型差異還是資料差異**。

所以:只由一個人抓資料、打包分享,其他人匯入。三個人各跑一次 `twdata fingerprint`,
**指紋一樣才代表是同一份資料**。之後任何「結果對不起來」的討論,第一步都是先比指紋。

指紋是依**內容**算的(列數、日期範圍、代號數、數值加總),
不是依檔案位元組 —— 所以同一份資料自己重建出來,指紋也會一樣。

## 匯入:先核對,再替換

指紋算的是 data/tidy/ 裡的**每一個** parquet。早期版本把資料包直接解壓蓋到 data/tidy/,
資料包裡沒有的檔案不會被刪 —— 換成區間比較短的資料包時留下來的 prices_2019.parquet、
或自己存進 data/tidy/ 的檔案,都會被算進指紋,於是**每次匯入都失敗、重新下載也沒用**,
只有把整個專案刪掉才會好;而且錯誤是在檔案已經被蓋掉之後才丟出來。

現在:解到 data/ 底下的暫存資料夾 → 在那裡核對 → 通過才把整個 data/tidy/ 換掉,
原本的內容搬到 data/tidy_backup_<時間>/(不刪)。核對不過的話 data/tidy/ 完全不會被動到。

## 簽章格式版本

指紋的算法跟著程式走(例如後來加上的可空布林欄 `flags`)。所以 MANIFEST 記錄打包時的
格式版本 `signature_version`,匯入時用**同一版**的算法核對:舊程式打包的資料包照樣能匯入;
比本機程式新的資料包會直接講「先 git pull」,不會叫人重新下載。
"""
from __future__ import annotations

import datetime as dt
import filecmp
import hashlib
import json
import shutil
import time
import zipfile
import zlib
from pathlib import Path

import pandas as pd

from . import config as C

MANIFEST = "MANIFEST.json"

# 簽章格式版本(寫進 MANIFEST 的 `signature_version`)。
# 改 `_table_signature` 的時候:版本 +1,並在 `_SIG_KEYS` 登記新版本有哪些鍵。
# 🔴 只能**加新鍵**,不要改舊鍵的算法(真的要改就換一個新鍵名)——
#    這樣「舊版的簽章 = 新版拿掉新鍵」,舊程式打包的資料包永遠驗得過。
SIG_VERSION = 2
_SIG_KEYS = {
    1: frozenset({"rows", "first", "last", "codes", "sum"}),
    2: frozenset({"rows", "first", "last", "codes", "sum", "flags"}),     # 可空布林欄(prices.listed)
}


class ImportFailed(RuntimeError):
    """匯入沒有完成。訊息裡已經寫了原因與下一步 —— `twdata import-data` 只印訊息、不印 traceback。"""


class BadPackage(ImportFailed, ValueError):
    """不是 `twdata package` 產生的檔案,或 zip 本身不完整、損壞。"""


def _table_signature(p: Path) -> dict:
    df = pd.read_parquet(p)
    sig: dict = {"rows": int(len(df))}
    for col in ("date", "ex_date"):
        if col in df.columns and len(df):
            d = pd.to_datetime(df[col])
            sig["first"], sig["last"] = str(d.min().date()), str(d.max().date())
            break
    if "code" in df.columns:
        sig["codes"] = int(df["code"].nunique())
    num = df.select_dtypes("number")
    # 數值加總:任何一格不一樣都會讓它變 —— 比列數敏感得多
    sig["sum"] = {c: round(float(num[c].sum(skipna=True)), 2) for c in sorted(num.columns)}
    # 可空布林欄(例如 prices.listed)決定 load_prices 會留哪些列 —— 同樣的價格、不同的旗標,
    # 讀出來就是不同的資料,指紋必須分得出來。只在有這種欄時才加這個鍵,舊資料的指紋不變。
    flags = {c: [int(df[c].eq(True).sum()), int(df[c].eq(False).sum())]
             for c in sorted(df.columns) if str(df[c].dtype) == "boolean"}
    if flags:
        sig["flags"] = flags
    return sig


def signatures(tidy: Path | None = None) -> dict:
    tidy = tidy or C.TIDY
    files = sorted(tidy.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{tidy} 裡沒有資料。先跑 `twdata build`,或 `twdata import-data 檔案.zip`")
    return {p.name: _table_signature(p) for p in files}


def _fp_of(sig: dict) -> str:
    blob = json.dumps(sig, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def fingerprint(tidy: Path | None = None) -> str:
    return _fp_of(signatures(tidy))


def _as_version(sig: dict, version: int) -> dict:
    """本機算出來的簽章 → 第 `version` 版的格式(拿掉那一版還沒有的鍵)。"""
    keys = _SIG_KEYS[version]
    return {name: {k: v for k, v in s.items() if k in keys} for name, s in sig.items()}


def _package_version(manifest: dict) -> int | None:
    """資料包是用第幾版簽章格式打包的。None = 比本機程式認得的版本都新。

    早期的 MANIFEST 沒有記版本,就看它的簽章用了哪些鍵,取**最舊**而且涵蓋得到的那一版。
    取最舊的一定對:新版只多了舊版沒有的鍵,其他鍵的算法都一樣(見 `_SIG_KEYS` 上面的規則)。
    """
    if "signature_version" in manifest:
        v = int(manifest["signature_version"])
        return v if v in _SIG_KEYS else None
    used = {k for s in manifest.get("tables", {}).values() for k in s}
    return next((v for v in sorted(_SIG_KEYS) if used <= _SIG_KEYS[v]), None)


def _date_range(sig: dict) -> tuple[str, str]:
    px = [s for n, s in sig.items() if n.startswith("prices_")]
    first = min((s["first"] for s in px if "first" in s), default="unknown")
    last = max((s["last"] for s in px if "last" in s), default="unknown")
    return first, last


def default_name(sig: dict, fp: str) -> str:
    """資料包的預設檔名:`twdata_tidy_{第一天}_{最後一天}_{指紋}.zip`。

    🔴 早期版本只帶「最後一天」。2019 回補之後的新資料跟舊的五年版最後一天都是
       2026-09-22 → **同名**,新的會直接蓋掉舊的,組員手上兩個同名檔案內容卻不同。
       只加起始日也不夠:同一個區間修了 bug 重建,區間一樣、內容不一樣,還是會撞名。
       所以檔名帶指紋 —— **檔名一樣 ⇔ 資料一樣**,匯入後 `twdata fingerprint` 印出來的
       要跟檔名最後那串一樣。
    """
    first, last = _date_range(sig)
    return f"twdata_tidy_{first}_{last}_{fp}.zip"


def package(out: Path | None = None, log=print) -> Path:
    """把 data/tidy/ 打包。預設檔名見 `default_name`(資料的起訖日 + 指紋,不是今天的日期)。"""
    sig = signatures()
    fp = _fp_of(sig)
    first, last = _date_range(sig)
    out = out or (C.REPO_ROOT.parent / default_name(sig, fp))
    manifest = {
        "fingerprint": fp,
        "signature_version": SIG_VERSION,
        "data_first_date": first,
        "data_last_date": last,
        "packaged_at": dt.datetime.now().isoformat(timespec="seconds"),
        "tables": sig,
        "how_to_import": "twdata import-data <這個 zip>",
    }
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(C.TIDY.glob("*.parquet")):
            z.write(p, arcname=p.name)
        z.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(out)
    mb = out.stat().st_size / 1048576
    log(f"  已打包 → {out}  ({mb:.1f} MB)")
    log(f"  資料 {first} ~ {last} · 指紋 {fp}")
    return out


def import_package(zip_path: Path, *, force: bool = False, log=print) -> str:
    """匯入組員分享的資料包,回傳匯入後的指紋(= 之後 `twdata fingerprint` 印的那個)。

    1. 解到 data/ 底下的暫存資料夾,在那裡核對指紋 —— 原本 data/tidy/ 裡的檔案混不進來
    2. 通過才把整個 data/tidy/ 換掉;原本的內容搬到 data/tidy_backup_<時間>/,不刪
    3. 核對不過就丟 `ImportFailed`,逐表列出哪裡不一樣;data/tidy/ 完全不動
    """
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到 {zip_path}")
    manifest = _read_manifest(zip_path)
    tidy = C.TIDY
    existing = sorted(tidy.glob("*.parquet")) if tidy.is_dir() else []
    if existing and not force:
        raise FileExistsError(
            f"{tidy} 已經有 {len(existing)} 個檔案。確定要換成這份的話加 --force"
            f"(原本的會整個搬到 {tidy.parent / 'tidy_backup_<時間>'},不會刪掉)")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tidy.parent.mkdir(parents=True, exist_ok=True)
    staging = _unused(tidy.parent / f"tidy_importing_{stamp}")
    try:
        _extract(zip_path, staging)
        fp, version = _verify(zip_path.name, manifest, staging, had_data=bool(existing))
        try:
            backup = _swap_in(staging, tidy, stamp)
        except OSError as e:
            raise ImportFailed(
                f"資料包核對通過,但換不掉 {tidy}:{e}\n"
                "多半是有程式正開著裡面的檔案(Jupyter、VS Code、檔案總管,或終端機正停在那個資料夾裡)。"
                "關掉之後再匯入一次。原本的資料沒有被動到。") from e
    finally:
        shutil.rmtree(staging, ignore_errors=True)     # 成功的話它已經改名成 data/tidy/,這裡不會刪到東西

    log(f"  已匯入 {zip_path.name} → {tidy}")
    first, last = _date_range(manifest.get("tables", {}))      # 早期的 MANIFEST 沒有起始日,從簽章推
    first, last = manifest.get("data_first_date", first), manifest.get("data_last_date", last)
    span = f"資料 {first} ~ {last}" if first != "unknown" else f"資料最後一天 {last}"
    if fp == manifest["fingerprint"]:
        log(f"  {span} · 指紋 {fp} ✅(與打包時一致)")
    else:
        log(f"  {span} · 指紋 {fp} ✅")
        log(f"  (資料包是舊版程式打包的:用當時的算法核對一致,當時記的指紋是 {manifest['fingerprint']};"
            f"現在的程式算出來是 {fp},跟組員對指紋時用這個)")
    if version is None:
        log("  (資料包是比較新的程式打包的,建議 `git pull` 更新程式)")
    # 記下這份資料包:`twdata doctor` 的新鮮度改跟資料包的最後一天比,不跟今天比
    # (指紋對得上才算數,之後自己抓新資料或重新 build 就不再適用)
    meta = tidy.parent / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "snapshot.json").write_text(json.dumps(
        {"package": zip_path.name, "fingerprint": fp, "data_first_date": first, "data_last_date": last,
         "imported_at": dt.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    if backup is not None and _same_files(backup, tidy):
        shutil.rmtree(backup, ignore_errors=True)      # 重複匯入同一份:逐位元組相同,不必多佔一份空間
        log("  原本的資料跟這份一模一樣,沒有另外留備份")
    elif backup is not None:
        mb = sum(p.stat().st_size for p in backup.rglob("*") if p.is_file()) / 1048576
        log(f"  原本的資料整個搬到 {backup}({mb:.0f} MB,沒有刪)")
        left = sorted(p.name for p in backup.iterdir() if not (tidy / p.name).exists())
        if left:
            log(f"  ⚠️ 這些不在這份資料包裡,只留在備份資料夾:{_names(left)}")
            log("     (上一份資料包留下的,或你自己存的 —— 自己的檔案請存在 data/tidy/ 以外的地方)")
        log("     確認新資料沒問題後,備份資料夾可以整個刪掉")
    return fp


def _read_manifest(zip_path: Path) -> dict:
    try:
        with zipfile.ZipFile(zip_path) as z:
            if MANIFEST not in z.namelist():
                raise BadPackage(f"{zip_path.name} 裡沒有 {MANIFEST} —— 這不是 `twdata package` 產生的檔案")
            return json.loads(z.read(MANIFEST).decode("utf-8"))
    except (zipfile.BadZipFile, zlib.error, EOFError) as e:
        raise BadPackage(_broken_zip(zip_path, e)) from None
    except json.JSONDecodeError as e:
        raise BadPackage(f"{zip_path.name} 裡的 {MANIFEST} 讀不懂({e})—— 請打包的人重新打包") from None


def _broken_zip(zip_path: Path, e: Exception) -> str:
    return (f"{zip_path.name} 解壓失敗({e})—— zip 本身不完整或損壞,多半是下載中斷、"
            "或雲端還沒同步完就開始下載。請重新下載,下載完確認檔案大小跟雲端上的一樣。")


def _extract(zip_path: Path, dest: Path) -> None:
    """把資料包裡的 parquet 解到 dest/(還不存在的資料夾)。

    zip 裡每個檔案都帶 CRC 檢查碼 —— 下載壞掉的話,在這一步就會被抓到,輪不到比指紋。
    """
    dest.mkdir(parents=True)
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = [n for n in z.namelist() if n.endswith(".parquet") and "/" not in n]
            if not names:
                raise BadPackage(f"{zip_path.name} 裡沒有任何資料表(.parquet)")
            for n in names:
                z.extract(n, dest)
    except (zipfile.BadZipFile, zlib.error, EOFError) as e:
        raise BadPackage(_broken_zip(zip_path, e)) from None
    except OSError as e:
        raise ImportFailed(f"解壓到 {dest} 失敗:{e}(硬碟空間夠嗎?)") from e


def _verify(zip_name: str, manifest: dict, staging: Path, *, had_data: bool) -> tuple[str, int | None]:
    """用資料包打包時那一版的簽章格式核對指紋。

    通過就回傳(現在格式的指紋, 資料包的格式版本);不通過就丟 `ImportFailed`,逐表說明哪裡不一樣。
    """
    got = signatures(staging)
    version = _package_version(manifest)
    # 比本機新的資料包也先用本機最新的算法試:新版只是多了鍵,沒用到新鍵的資料照樣對得上
    view = _as_version(got, SIG_VERSION if version is None else version)
    if _fp_of(view) == manifest["fingerprint"]:
        return _fp_of(got), version
    raise ImportFailed(_explain_mismatch(zip_name, manifest, view, newer=version is None, had_data=had_data))


def _explain_mismatch(zip_name: str, manifest: dict, got: dict, *, newer: bool, had_data: bool) -> str:
    """指紋不符:逐表和 MANIFEST['tables'] 比對,講清楚哪裡不一樣、下一步做什麼。

    走到這裡時,zip 裡每個檔案都已經通過 CRC 檢查 —— 解出來的跟打包的人壓進去的一個位元組都不差,
    所以「重新下載」幾乎不會有用。真正的成因是兩邊程式的算法不同(→ git pull),
    或資料包本身前後不一致(→ 請打包的人重新打包),訊息要把這兩種分開講。
    """
    want = manifest.get("tables", {})
    unknown = {k for s in want.values() for k in s} - _SIG_KEYS[SIG_VERSION]   # 本機程式不會算的鍵
    newer = newer or bool(unknown)
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    changed = {}
    for name in sorted(set(want) & set(got)):
        keys = sorted(k for k in set(want[name]) | set(got[name]) if want[name].get(k) != got[name].get(k))
        if keys:
            changed[name] = keys
    same_tables = not (missing or extra or changed)

    lines = [f"{zip_name} 解壓後的指紋 {_fp_of(got)} 與打包時的 {manifest['fingerprint']} 不符。"
             "逐表和 MANIFEST 比對(MANIFEST 記的 → 解壓後算的):"]
    if missing:
        lines.append(f"  · 少了 {len(missing)} 個表(MANIFEST 有、zip 裡沒有):{_names(missing)}")
    if extra:
        lines.append(f"  · 多了 {len(extra)} 個表(zip 裡有、MANIFEST 沒記):{_names(extra)}")
    groups: dict[str, list[str]] = {}          # 差在同一個地方的表合成一行(例如每個價格表都只差 flags)
    for name, keys in changed.items():
        groups.setdefault(_describe(keys, want[name], got[name], unknown), []).append(name)
    show = 8
    for desc, names in list(groups.items())[:show]:
        who = names[0] if len(names) == 1 else f"{len(names)} 個表({_names(names, 3)})"
        lines.append(f"  · {who} 內容不同:{desc}")
    if len(groups) > show:
        lines.append(f"  · …另外 {sum(len(n) for n in list(groups.values())[show:])} 個表也不同")
    if same_tables:
        lines.append("  · 每個表都一樣,只有總指紋對不上")

    if newer:
        ver = manifest.get("signature_version")
        fmt = f"(資料包是簽章格式 v{ver},你的程式只認得到 v{SIG_VERSION})" if ver is not None else ""
        new = f",多了你的程式還不會算的項目({'、'.join(sorted(unknown))})" if unknown else ""
        lines.append(f"→ 程式版本比打包的人舊{fmt}:資料包是用比較新的算法打包的{new}。")
        if not (missing or extra) and all(set(ks) <= unknown for ks in changed.values()):
            lines.append("  你的程式算得出來的部分全都對得上 —— 檔案沒有壞,重新下載沒有用。")
        lines.append("  先 `git pull` 更新程式,再匯入一次。")
    elif same_tables:
        lines.append("→ 總指紋的算法跟你的程式不一樣,多半是兩邊的程式版本不同:"
                     "先 `git pull` 更新程式,再匯入一次。")
        lines.append("  還是一樣的話,MANIFEST 可能被手動改過 —— 請打包的人重新打包。")
    else:
        lines.append("→ zip 裡每個檔案都通過了 CRC 檢查,跟打包的人壓進去的一模一樣 —— "
                     "重新下載同一個檔案不會比較好。")
        lines.append("  1. 先 `git pull` 更新程式,再匯入一次")
        lines.append("  2. 還是不符:把這整段訊息貼到群組給打包的人看,資料包可能要重新打包")
    lines.append(f"{C.TIDY} 沒有被動到" + ("(還是原本的資料)。" if had_data else "。"))
    return "\n".join(lines)


def _describe(keys: list[str], want: dict, got: dict, unknown: set) -> str:
    out = []
    for k in keys:
        if k in unknown:
            out.append(f"{k}(你的程式還不會算這一項)")
        elif k == "sum" and isinstance(want.get(k), dict) and isinstance(got.get(k), dict):
            cols = [c for c in sorted(set(want[k]) | set(got[k])) if want[k].get(c) != got[k].get(c)]
            out.append(f"數值加總不同({', '.join(cols)})")
        else:
            out.append(f"{k} {want.get(k, '(沒有)')} → {got.get(k, '(沒有)')}")
    return "、".join(out)


def _names(names: list[str], n: int = 6) -> str:
    return "、".join(names[:n]) + (f" …共 {len(names)} 個" if len(names) > n else "")


def _swap_in(staging: Path, tidy: Path, stamp: str) -> Path | None:
    """核對過的暫存資料夾 → data/tidy/。原本的 data/tidy/ 整個改名成 tidy_backup_<時間>/。

    用改名而不是複製:同一顆硬碟上改名是一瞬間的事,不會停在「換到一半」。
    回傳備份資料夾;原本沒有資料夾或是空的就不需要備份,回傳 None。
    """
    backup = None
    if tidy.exists():
        if any(tidy.iterdir()):
            backup = _unused(tidy.parent / f"tidy_backup_{stamp}")
            _rename(tidy, backup)
        else:
            tidy.rmdir()
    try:
        _rename(staging, tidy)
    except BaseException:
        if backup is not None:                 # 換不進去就把原本的改回來,不能讓 data/tidy/ 消失
            try:
                _rename(backup, tidy)
            except OSError as e:
                raise ImportFailed(f"換資料換到一半失敗:原本的資料現在在 {backup},"
                                   f"請手動把它改名回 {tidy.name}({e})") from e
        raise
    return backup


def _rename(src: Path, dst: Path, tries: int = 6) -> None:
    """Windows 上剛寫好的檔案常被防毒或索引服務短暫開著,資料夾改名會失敗 —— 等一下再試。"""
    for i in range(tries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.5)


def _unused(p: Path) -> Path:
    q, i = p, 1
    while q.exists():
        i += 1
        q = p.with_name(f"{p.name}_{i}")
    return q


def _same_files(a: Path, b: Path) -> bool:
    """兩個資料夾的檔案是否一模一樣(檔名相同、內容逐位元組相同)。"""
    names = sorted(p.name for p in a.iterdir())
    return names == sorted(p.name for p in b.iterdir()) and all(
        (a / n).is_file() and filecmp.cmp(a / n, b / n, shallow=False) for n in names)
