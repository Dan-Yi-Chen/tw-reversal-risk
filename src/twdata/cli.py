"""命令列入口。

    twdata universe                       # 抓上市/上櫃名冊(含創新板)
    twdata fetch --from 2020-01-01        # 抓逐日全市場行情(可續跑,中斷再跑不會重抓)
    twdata corp-actions --from 2020-01    # 抓除權息
    twdata disposition --from 2020-01     # 抓處置股
    twdata build                          # raw → tidy parquet
    twdata doctor                         # 品質檢查(有 FAIL 回 exit 1)
    twdata all --from 2020-01-01          # 以上全部,一行搞定

沒裝成套件也能跑:  python -m twdata.cli <指令>
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

from . import config as C


def _date(s: str) -> dt.date:
    if s.lower() in ("today", "今天"):
        return dt.date.today()
    if len(s) == 7:                       # YYYY-MM
        return dt.date.fromisoformat(s + "-01")
    return dt.date.fromisoformat(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="twdata", description="台股公開資料下載(上市/上櫃/創新板)")
    ap.add_argument("--home", help=f"資料夾位置(預設 {C.HOME};也可用環境變數 TWDATA_HOME)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, helptext in [("universe", "抓名冊"), ("build", "raw → tidy"), ("doctor", "品質檢查"),
                           ("schema", "重新產生 docs/SCHEMA.md(改過 schema.py 之後要跑)"),
                           ("sources", "列出所有已註冊的資料來源")]:
        sub.add_parser(name, help=helptext)
    for name, helptext in [("fetch", "抓逐日行情(證交所直連,備援/交叉驗證)"),
                           ("fetch-finmind", "抓日行情(FinMind,主要來源)"),
                           ("margin", "抓融資融券(FinMind)"),
                           ("corp-actions", "抓除權息"),
                           ("disposition", "抓處置股"), ("all", "全部跑一遍")]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--from", dest="start", default="2020-01-01", help="起始日 YYYY-MM-DD(預設 2020-01-01)")
        p.add_argument("--to", dest="end", default="today", help="結束日,預設今天")
        p.add_argument("--force", action="store_true", help="已存在的檔案也重抓")
        if name in ("fetch", "all"):
            p.add_argument("--keep-all", action="store_true",
                           help="連 ETF/權證都存(預設只存 4 位數代號的普通股,省 10 倍空間)")
    args = ap.parse_args(argv)

    if args.home:
        import os
        os.environ["TWDATA_HOME"] = args.home
        print("⚠️  --home 要在程式啟動前設定才會生效,請改用環境變數 TWDATA_HOME", file=sys.stderr)
        return 2

    C.ensure_dirs()
    print(f"[資料夾] {C.HOME}")
    start = _date(getattr(args, "start", "2020-01-01"))
    end = _date(getattr(args, "end", "today"))
    force = getattr(args, "force", False)
    keep_all = getattr(args, "keep_all", False)

    from . import build as build_mod
    from . import corporate_actions, disposition, finmind_source, prices, quality, universe

    def do_finmind(kind: str) -> int:
        """FinMind 逐檔抓。碰到額度上限就乾淨地停下來並告訴使用者怎麼續。"""
        fn = finmind_source.fetch_prices if kind == "price" else finmind_source.fetch_margin
        try:
            s = fn(start, end, force=force)
        except finmind_source.RateLimited as e:
            print(f"\n⏸  {e}")
            return 2
        print(f"  完成:新抓 {s['fetched']:,} 檔 · 跳過 {s['skipped']:,} · "
              f"無資料 {s['empty']:,} · 共 {s['rows']:,} 列")
        return 0

    def do_universe():
        for mkt in ("TWSE", "TPEX"):
            n = universe.fetch_roster(mkt, force=force)
            print(f"  {mkt} 名冊:{'已有今日快照,跳過' if n == -1 else f'{n:,} bytes'}")

    def do_fetch():
        print(f"[抓取] {start} → {end}(逐交易日全市場快照)")
        s = prices.fetch_range(start, end, keep_all=keep_all, force=force)
        print(f"  完成:新抓 {s['fetched']:,} · 跳過 {s['skipped']:,} · 非交易日 {s['holiday']:,} · "
              f"失敗 {len(s['failed']):,} · 共 {s['rows']:,} 列")
        if s["failed"]:
            print("  ⚠️  失敗清單(可重跑補):")
            for f in s["failed"][:10]:
                print(f"     {f['date']} {f['market']}: {f['error'][:100]}")
        return len(s["failed"])

    if args.cmd == "schema":
        from pathlib import Path
        from . import schema as sch
        p = Path(__file__).resolve().parents[2] / "docs" / "SCHEMA.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sch.schema_markdown(), encoding="utf-8")
        print(f"  已寫出 {p}(共 {len(sch.ALL_TABLES)} 張表)")
        print("  ⚠️ 這份是自動產生的,不要手改;改規格請改 src/twdata/schema.py")
        return 0
    if args.cmd == "sources":
        from . import registry
        print(f"\n  已註冊 {len(registry.SOURCES)} 個來源(`all` 依 order 由小到大執行):\n")
        print(f"  {'指令':<16}{'順序':>4}  {'產生的表':<14}{'要 token':<9}說明")
        print("  " + "-" * 82)
        for s in registry.in_order():
            print(f"  {s.name:<16}{s.order:>4}  {s.table.name:<14}"
                  f"{'是' if s.needs_token else '—':<9}{s.desc}")
        print("\n  新增來源的步驟寫在 CONTRIBUTING.md(三步:schema → 模組 → registry)\n")
        return 0

    if args.cmd == "universe":
        do_universe()
    elif args.cmd == "fetch":
        return 1 if do_fetch() else 0
    elif args.cmd == "fetch-finmind":
        return do_finmind("price")
    elif args.cmd == "margin":
        return do_finmind("margin")
    elif args.cmd == "corp-actions":
        corporate_actions.fetch_range(start, end, force=force)
    elif args.cmd == "disposition":
        disposition.fetch_range(start, end, force=force)
    elif args.cmd == "build":
        print(build_mod.build_all())
    elif args.cmd == "doctor":
        return quality.doctor()
    elif args.cmd == "all":
        do_universe()
        # 證交所逐日快照要先跑 —— FinMind 的代號清單從它來(那份才含已下市公司)
        nfail = do_fetch()
        print("[抓取] FinMind 日行情(主要來源)")
        rc_p = do_finmind("price")
        print("[抓取] FinMind 融資融券")
        rc_m = do_finmind("margin")
        print("[抓取] 除權息")
        corporate_actions.fetch_range(start, end, force=force)
        print("[抓取] 處置股")
        disposition.fetch_range(start, end, force=force)
        print("[build]")
        build_mod.build_all()
        rc = quality.doctor()
        if rc_p == 2 or rc_m == 2:
            print("⏸  FinMind 額度用完,已抓到的都 build 好了。等額度恢復重跑同一個指令會續抓。")
        return rc or (1 if nfail else 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
