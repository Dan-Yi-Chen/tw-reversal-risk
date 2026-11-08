"""Command line for all-market feature generation; source data is read-only."""
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from feature32 import FEATURES,SPEC,build_features,load_prices
PACKAGE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description="Build the frozen32 features from the tidy data directory.")
    p.add_argument("--data-dir",required=True,type=Path)
    p.add_argument("--history-start",default="2019-01-01")
    p.add_argument("--end",help="Latest observable daily quote, e.g.2026-09-22")
    p.add_argument("--event-start",help="Filter output after computing full history/context")
    p.add_argument("--codes",nargs="+",help="Filter output stocks only; context still uses all stocks")
    p.add_argument("--output",type=Path,default=PACKAGE/"outputs/selected32.parquet")
    args=p.parse_args();target=args.output.resolve();data_dir=args.data_dir.resolve()
    allowed=(PACKAGE/"outputs").resolve()
    if not target.is_relative_to(allowed): p.error("Output must be inside feature32/outputs (Git ignored).")
    if data_dir==allowed or data_dir.is_relative_to(allowed) or target.is_relative_to(data_dir): p.error("Raw data directory must be separate from outputs.")
    if target.suffix.lower() not in (".parquet",".csv"): p.error("Output suffix must be .parquet or .csv")
    print("Reading all common stocks; source files are read-only.",flush=True)
    prices=load_prices(data_dir,args.history_start,args.end,adjust=True,with_margin=True)
    frame=build_features(prices,progress=True)
    if args.event_start: frame=frame.loc[frame.date.ge(args.event_start)]
    if args.codes: frame=frame.loc[frame.code.isin(args.codes)]
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.suffix.lower()==".csv": frame.to_csv(target,index=False,encoding="utf-8-sig")
    else: frame.to_parquet(target,index=False,compression="zstd")
    meta={"config":SPEC["config"],"features":list(FEATURES),"feature_count":32,"rows":len(frame),
        "data_directory":str(data_dir),"history_start":args.history_start,"history_end":str(prices.date.max()),
        "output_event_start":args.event_start,"output_codes":args.codes,"all_market_context_before_output_filter":True,
        "prediction_clock":SPEC["prediction_clock"],"labels_generated":False,"created_utc":datetime.now(timezone.utc).isoformat()}
    target.with_suffix(".metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Saved {len(frame):,} events x32 features: {target}",flush=True)
if __name__=="__main__": main()
