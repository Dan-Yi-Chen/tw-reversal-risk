"""Build the frozen selected32 schema without importing research or Danny modules."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ._vendor.events import find_events
from ._vendor.load import load_prices
from ._vendor.margin import margin_features
from ._vendor.technical import technical_features

SPEC=json.loads(Path(__file__).with_name("spec.json").read_text(encoding="utf-8"))
FEATURES=tuple(SPEC["features"])
BASE_FEATURES=FEATURES[:26]
NEW_FEATURES=FEATURES[26:]
_REQUIRED=["code","date","adj_open","adj_high","adj_low","adj_close","turnover_twd",
    "volume_shares","margin_balance","margin_limit","margin_buy","margin_sell","short_balance","short_buy","short_sell"]

def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Select exactly32 numeric inputs in frozen order; keep NaN, reject infinity."""
    if frame.columns.duplicated().any(): raise ValueError("Duplicate input column names.")
    missing=[n for n in FEATURES if n not in frame]
    if missing: raise ValueError("Missing engineered features: "+", ".join(missing))
    x=frame.loc[:,list(FEATURES)].astype(float)
    if np.isinf(x.to_numpy()).any(): raise ValueError("Infinite feature values are invalid.")
    return x

def _new_stock_features(g: pd.DataFrame) -> pd.DataFrame:
    # Same valid-quote sequence, matrix shifts and arithmetic as research stock_features.
    g=g.loc[g.adj_close.notna()].set_index("date")
    c=g.adj_close.astype(float);a=g.turnover_twd.astype(float)
    matrix=np.column_stack([c.shift(k).to_numpy() for k in range(6,0,-1)])
    valid=np.isfinite(matrix).all(axis=1)&(matrix>0).all(axis=1)
    r=np.log(matrix[valid,1:]/matrix[valid,:-1]);absolute=np.abs(r).sum(axis=1)
    out=pd.DataFrame(np.nan,index=c.index,columns=list(NEW_FEATURES[:3]))
    out.loc[valid,"rally_acceleration_2v3"]=r[:,-2:].mean(axis=1)-r[:,:3].mean(axis=1)
    with np.errstate(invalid="ignore",divide="ignore"):
        out.loc[valid,"rally_efficiency_5"]=r.sum(axis=1)/np.where(absolute>0,absolute,np.nan)
    amounts=np.column_stack([a.shift(k).to_numpy() for k in range(5,0,-1)])
    valid=valid&np.isfinite(amounts).all(axis=1)&(amounts>=0).all(axis=1)&(amounts.sum(axis=1)>0)
    m=amounts[valid]
    out.loc[valid,"amount_concentration5"]=m.max(axis=1)/m.sum(axis=1)
    return out.replace([np.inf,-np.inf],np.nan)

def _market_features(tech: pd.DataFrame) -> pd.DataFrame:
    d=tech[["code","date","ret_1","ret_5"]].sort_values(["date","code"]).reset_index(drop=True).copy()
    for col in ["ret_1","ret_5"]: d[col]=d[col].where(np.isfinite(d[col]))
    d["_surge"]=d.ret_5.ge(.15).astype(float).where(d.ret_5.notna())
    grouped=d.groupby("date",sort=False)
    s=grouped.agg(market_median_ret5=("ret_5","median"),market_surge_share5=("_surge","mean"),
        valid1=("ret_1","count"),valid5=("ret_5","count"))
    s["market_return_iqr1"]=grouped.ret_1.quantile(.75)-grouped.ret_1.quantile(.25)
    s.loc[s.valid1.lt(30),"market_return_iqr1"]=np.nan
    s.loc[s.valid5.lt(30),["market_median_ret5","market_surge_share5"]]=np.nan
    return s[["market_median_ret5","market_return_iqr1","market_surge_share5"]]

def build_features(prices: pd.DataFrame, events: pd.DataFrame | None=None, *, progress=False) -> pd.DataFrame:
    """All-market adjusted quote history -> (code,date)+32 for event dates.

    prices must contain the full common-stock cross section, not just event stocks.
    events limits output rows only; no model, target or future outcome is required.
    Default events use the frozen five-session15% rally/first-down rule.
    """
    if prices.columns.duplicated().any(): raise ValueError("Duplicate input column names.")
    missing=[n for n in _REQUIRED if n not in prices]
    if missing: raise ValueError("Missing prices fields: "+", ".join(missing))
    px=prices[_REQUIRED].copy()
    if px[["code","date"]].isna().any().any(): raise ValueError("Missing quote keys.")
    px["code"]=px.code.astype(str);px["date"]=pd.to_datetime(px.date)
    if px.date.dt.tz is not None: raise ValueError("Use timezone-naive local daily dates.")
    if px.duplicated(["code","date"]).any(): raise ValueError("Duplicate code/date quotes.")
    px=px.sort_values(["code","date"]).reset_index(drop=True)
    ev=find_events(px)[["code","date"]] if events is None else events[["code","date"]].copy()
    if ev[["code","date"]].isna().any().any(): raise ValueError("Missing event keys.")
    ev["code"]=ev.code.astype(str);ev["date"]=pd.to_datetime(ev.date)
    if ev.duplicated(["code","date"]).any(): raise ValueError("Duplicate event keys.")
    ev=ev.sort_values(["code","date"]).reset_index(drop=True)
    quotes=px.loc[px.adj_close.notna(),["code","date"]]
    if len(ev.merge(quotes,on=["code","date"],how="inner"))!=len(ev): raise ValueError("Event date lacks valid adjusted close.")
    if ev.empty: return pd.DataFrame(columns=["code","date",*FEATURES])
    if progress: print(f"Calculating daily/weekly indicators on {len(px):,} all-market quotes...",flush=True)
    tech=technical_features(px)
    market=_market_features(tech)
    selected=ev.merge(tech[["code","date",*BASE_FEATURES[:21]]],on=["code","date"],how="left",validate="one_to_one")
    del tech
    margin=margin_features(px)
    selected=selected.merge(margin[["code","date",*BASE_FEATURES[21:]]],on=["code","date"],how="left",validate="one_to_one")
    del margin
    if progress: print("Calculating rally path, amount allocation and market context...",flush=True)
    parts=[];quote_groups=px.groupby("code",sort=False)
    for code,rows in ev.groupby("code",sort=False):
        values=_new_stock_features(quote_groups.get_group(code)).reindex(pd.DatetimeIndex(rows.date))
        values["code"]=code;parts.append(values.rename_axis("date").reset_index())
    selected=selected.merge(pd.concat(parts,ignore_index=True),on=["code","date"],how="left",validate="one_to_one")
    selected=selected.merge(market,left_on="date",right_index=True,how="left",validate="many_to_one")
    selected=selected[["code","date",*FEATURES]]
    feature_matrix(selected)
    return selected
