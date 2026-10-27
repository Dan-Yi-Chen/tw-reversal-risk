"""命令列入口(韓股)。

    krdata import-data 檔案.zip   # 組員:匯入資料包(最常用的就這一行)
    krdata fingerprint            # 印出指紋,三個人要一樣
    krdata check                  # 健康檢查(有 FAIL 回 exit 1)

    krdata download               # 負責資料的人:抓清單 + 每檔日 K(約 4,100 檔,一個多小時,中斷再跑會續抓)
    krdata build                  # raw → tidy
    krdata package                # 打包給組員
    krdata crosscheck --n 60      # 跟 Yahoo Finance 抽樣比對收盤價(要連網,負責資料的人跑一次)

沒裝成套件也能跑:  python -m krdata <指令>
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from twdata.share import ImportFailed

from . import config as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="krdata", description="韓股日 K(KOSPI + KOSDAQ),跟 SOTA 論文比較用")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="抓清單 + 每檔日 K(已經抓過的檔不重抓)")
    p.add_argument("--refresh-list", action="store_true", help="重抓股票清單")
    p.add_argument("--force", action="store_true", help="每檔日 K 全部重抓(要更新到今天時用)")
    for name, helptext in [("build", "raw → tidy"), ("check", "健康檢查"), ("fingerprint", "印出指紋")]:
        sub.add_parser(name, help=helptext)
    p = sub.add_parser("crosscheck", help="跟 Yahoo Finance 抽樣比對收盤價(要連網)")
    p.add_argument("--n", type=int, default=60, help="抽幾檔(預設 60)")
    p = sub.add_parser("package", help="打包 data/kr/tidy/")
    p.add_argument("--out", help="輸出路徑(預設放在 repo 的上一層資料夾)")
    p = sub.add_parser("import-data", help="匯入韓股資料包")
    p.add_argument("zip", help="krdata package 產生的 zip 檔")
    p.add_argument("--force", action="store_true", help="本機已有資料時換掉(原本的搬到備份資料夾)")
    a = ap.parse_args(argv)
    print(f"韓股資料夾:{C.HOME}")

    if a.cmd == "download":
        from .download import fetch_listings, fetch_prices
        today = dt.date.today()
        if a.refresh_list or not (C.RAW_KIND / "delisted.html").exists():
            fetch_listings(today)
        fetch_prices(today, force=a.force)
    elif a.cmd == "build":
        from .build import build
        build()
    elif a.cmd == "check":
        from .quality import run
        return 1 if any(r["level"] == "FAIL" for r in run()) else 0
    elif a.cmd == "crosscheck":
        from .crosscheck import run as crosscheck
        crosscheck(a.n).to_csv(C.META / "crosscheck.csv", index=False)
        print(f"  逐檔結果 → {C.META / 'crosscheck.csv'}")
    elif a.cmd == "fingerprint":
        from .share import fingerprint
        print(f"  指紋 {fingerprint()}")
    elif a.cmd == "package":
        from .share import package
        package(Path(a.out) if a.out else None)
    elif a.cmd == "import-data":
        from .share import import_package
        try:
            import_package(Path(a.zip), force=a.force)
        except (ImportFailed, FileExistsError, FileNotFoundError) as e:
            print(f"❌ {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
