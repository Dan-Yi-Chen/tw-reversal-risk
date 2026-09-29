"""打包與分享資料 —— 讓三個人手上是**同一份**資料。

    twdata package                 # 把 data/tidy/ 打包成 zip(附 MANIFEST.json)
    twdata import-data 檔案.zip     # 組員解壓到自己的 data/tidy/,並核對內容
    twdata fingerprint             # 印出本機資料的指紋

## 為什麼要指紋

組員各自抓資料的話,抓取日期、網路狀況不同就會有微小差異。
到時候 A 的模型 AUC 0.68、B 的 0.66,**你們分不清是模型差異還是資料差異**。

所以:只由一個人抓資料、打包分享,其他人匯入。三個人各跑一次 `twdata fingerprint`,
**指紋一樣才代表是同一份資料**。之後任何「結果對不起來」的討論,第一步都是先比指紋。

指紋是依**內容**算的(列數、日期範圍、代號數、數值加總),
不是依檔案位元組 —— 所以同一份資料自己重建出來,指紋也會一樣。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from . import config as C

MANIFEST = "MANIFEST.json"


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


def fingerprint(tidy: Path | None = None) -> str:
    sig = signatures(tidy)
    blob = json.dumps(sig, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def package(out: Path | None = None, log=print) -> Path:
    """把 data/tidy/ 打包。檔名帶**資料的最後一天**(不是今天),那才是有意義的版本號。"""
    sig = signatures()
    last = max((s.get("last", "") for n, s in sig.items() if n.startswith("prices_")), default="unknown")
    out = out or (C.REPO_ROOT.parent / f"twdata_tidy_{last}.zip")
    fp = fingerprint()
    manifest = {
        "fingerprint": fp,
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
    log(f"  資料最後一天 {last} · 指紋 {fp}")
    return out


def import_package(zip_path: Path, *, force: bool = False, log=print) -> str:
    """解壓到 data/tidy/,並核對解壓後的指紋是否等於打包時的指紋。"""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到 {zip_path}")
    with zipfile.ZipFile(zip_path) as z:
        if MANIFEST not in z.namelist():
            raise ValueError(f"{zip_path.name} 裡沒有 {MANIFEST} —— 這不是 `twdata package` 產生的檔案")
        manifest = json.loads(z.read(MANIFEST).decode("utf-8"))
        C.TIDY.mkdir(parents=True, exist_ok=True)
        existing = list(C.TIDY.glob("*.parquet"))
        if existing and not force:
            raise FileExistsError(
                f"{C.TIDY} 已經有 {len(existing)} 個檔案。會被覆蓋 —— "
                f"確定要換成這份的話加 --force(原本的會被取代)")
        for name in z.namelist():
            if name.endswith(".parquet"):
                z.extract(name, C.TIDY)
    got = fingerprint()
    want = manifest["fingerprint"]
    if got != want:
        raise RuntimeError(f"解壓後的指紋 {got} 與打包時的 {want} 不符 —— 檔案可能損壞,請重新下載")
    log(f"  已匯入 {zip_path.name} → {C.TIDY}")
    log(f"  資料最後一天 {manifest['data_last_date']} · 指紋 {got} ✅(與打包時一致)")
    return got
