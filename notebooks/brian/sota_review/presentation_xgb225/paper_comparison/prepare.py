"""Matched Taiwan comparisons against the two reference methods. Writes only in Brian."""
from __future__ import annotations
import sys,os,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent.parent;H=P/'paper_comparison';B=P.parents[1];sys.path.insert(0,str(P))
import analyse_xgb as previous
c=previous.c
R=c.RUN/'paper_comparison'
import numpy as np,pandas as pd
from twrisk.labels import KANG_KIM,make_labels
from twrisk.features import technical_features,margin_features,paper_features,PAPER_FEATURES
from twrisk.features.technical import _ewm
from twrisk.features.dynamics import stock_dynamics,breadth_by_date
from scipy.stats import skew,kurtosis
import pywt
KEY=['code','date'];COLS=list(c.COLS225);SEEDS=(0,1,2);CAP=600;WINDOW=100
CAND=['rsi_14','cci_20','mfi_14','macd','macd_signal','macd_hist','adx_14','atr_14','bb_pct_b','bb_width','flow_ratio_20']+list(PAPER_FEATURES)+['kang_ema_gap5','kang_ema_gap20','kang_ema_gap60','bb_high_gap','bb_low_gap']
WAVE=[f'chung_{band}_{stat}' for band in ('cA3','cD3','cD2','cD1') for stat in ('energy','std','skew','kurt')]
P22=['chung_high52','chung_low52','chung_month','chung_turnover','chung_mkt_ret60','chung_mkt_rvol20']+WAVE
RAW=['adj_open','adj_high','adj_low','adj_close','volume_shares']
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def sha(p):return c.sha(p)
def save(name,rows):pd.DataFrame(rows).to_csv(H/name,index=False)
def prepare():
    previous.check();R.mkdir(exist_ok=True,parents=True)
    if (R/'features.parquet').exists():raise FileExistsError('Prepared panel already exists')
    px=c.load_prices(end=c.END,adjust=True,with_margin=True).sort_values(KEY).reset_index(drop=True)
    mk=c.load_market(end=c.END);valid=px.loc[px.adj_close.notna(),KEY+RAW+['turnover_twd','market']].copy().reset_index(drop=True)
    gg=valid.groupby('code',sort=False)
    bad=~np.isfinite(valid[RAW].to_numpy(float)).all(axis=1)|(valid[RAW[:4]].le(0).any(axis=1))|valid.volume_shares.lt(0)
    seqok=bad.groupby(valid.code,sort=False).transform(lambda v:v.rolling(WINDOW,min_periods=WINDOW).sum()).eq(0)
    seqflags=valid[KEY].assign(seq_ok=seqok)
    # Source paper label, all stock-days; deterministic within-month sampling without examining y.
    lab=make_labels(px,KANG_KIM,include_holdout=True).merge(seqflags,on=KEY,how='left',validate='one_to_one')
    eligible=lab.loc[lab.y.notna()&lab.seq_ok.fillna(False)].copy()
    rng=np.random.default_rng(20261120);parts=[];counts=[]
    for month,g in eligible.groupby(eligible.date.dt.to_period('M'),sort=True):
        n=min(CAP,len(g));take=np.sort(rng.choice(len(g),n,replace=False));parts.append(g.iloc[take]);counts.append({'month':str(month),'eligible':len(g),'sampled':n})
    kang=pd.concat(parts,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    kang.to_parquet(R/'kang_rows.parquet',index=False);save('kang_monthly_sample.csv',counts)
    # Native quarter-end crash task: same 16/2/1/1 shape and 10 folds, shifted to local coverage.
    cal=pd.DatetimeIndex(sorted(valid.date.unique()));qs=pd.Series(cal).groupby(cal.to_period('Q')).max()
    qs=pd.DatetimeIndex(qs.loc['2017Q1':'2026Q2'].to_numpy());assert len(qs)==38
    obs=[]
    for code,q in gg:
        q=q.reset_index(drop=True);pos=np.flatnonzero(q.date.isin(qs));pos=pos[(pos>=60)&(pos+60<len(q))]
        if not len(pos):continue
        close=q.adj_close.to_numpy(float);rvol=pd.Series(close).pct_change().rolling(60).std().to_numpy()
        pos=pos[np.isfinite(rvol[pos])&(rvol[pos]>0)]
        if not len(pos):continue
        w=close[pos[:,None]+np.arange(61)[None,:]];mdd=np.max(1-w/np.maximum.accumulate(w,axis=1),axis=1)
        obs.append(pd.DataFrame({'code':code,'date':q.date.iloc[pos].to_numpy(),'label_end':q.date.iloc[pos+60].to_numpy(),'y':(mdd>.4).astype(int),'future_mdd':mdd,'rvol60':rvol[pos]}))
    chung=pd.concat(obs,ignore_index=True);qmap={dt:i for i,dt in enumerate(qs)};chung['qi']=chung.date.map(qmap)
    folds=[]
    for k in range(10):
        t=19+2*k;folds.append({'fold':k,'train':[t-19,t-4],'valid':[t-3,t-2],'test':t,'validation_start':str(qs[t-3].date()),'test_date':str(qs[t].date())})
    chung.to_parquet(R/'chung_rows.parquet',index=False);dump(H/'chung_folds.json',folds)
    main=previous.load()[KEY+['y','label_end','first_drop']].copy()
    main=main.merge(seqflags,on=KEY,how='left',validate='one_to_one');main.to_parquet(R/'main_rows.parquet',index=False)
    target=pd.concat([main[KEY],kang[KEY],chung[KEY]],ignore_index=True).drop_duplicates().sort_values(KEY).reset_index(drop=True)
    target['rowid']=np.arange(len(target));seq=np.lib.format.open_memmap(R/'sequences.npy',mode='w+',dtype='float32',shape=(len(target),WINDOW,5));seq[:]=np.nan
    breadth=breadth_by_date(px,mk).reset_index()
    tx=mk.loc[mk.series.eq('TAIEX')].sort_values('date').set_index('date').close.astype(float)
    market=pd.DataFrame({'chung_mkt_ret60':tx/tx.shift(60)-1,'chung_mkt_rvol20':tx.pct_change().rolling(20).std()}).rename_axis('date').reset_index()
    codes=list(target.code.unique());pieces=[]
    for off in range(0,len(codes),120):
        cs=codes[off:off+120];q=px.loc[px.code.isin(cs)];at=target.loc[target.code.isin(cs)]
        tech=technical_features(q);marg=margin_features(q)
        f=(at.merge(tech[KEY+c.TECH],on=KEY,how='left',validate='one_to_one').merge(marg[KEY+c.MARGIN],on=KEY,how='left',validate='one_to_one').merge(stock_dynamics(q,at,tech=tech,margin=marg),on=KEY,validate='one_to_one'))
        extra=paper_features(q);dd=q.loc[q.adj_close.notna()].sort_values(KEY).reset_index(drop=True)
        for n in (5,20,60):
            ma=_ewm(dd.code,dd.adj_close.astype(float),alpha=2/(n+1),min_periods=n)
            extra=extra.merge(dd[KEY].assign(**{f'kang_ema_gap{n}':dd.adj_close.to_numpy()/ma.to_numpy()-1}),on=KEY,validate='one_to_one')
        # Recover the source indicators that are outside the frozen 56.
        missing=[x for x in CAND if x in tech and x not in f]
        if missing:f=f.merge(tech[KEY+missing],on=KEY,how='left',validate='one_to_one')
        f=f.merge(extra,on=KEY,how='left',validate='one_to_one')
        blocks=[]
        for code,req in at.groupby('code',sort=False):
            z=dd.loc[dd.code.eq(code)].reset_index(drop=True);pos=pd.Index(z.date).get_indexer(req.date);assert (pos>=0).all()
            close=z.adj_close.to_numpy(float);vol=z.volume_shares.to_numpy(float);raw=z[RAW].to_numpy(float)
            ma=pd.Series(close).rolling(20).mean().to_numpy();sd=pd.Series(close).rolling(20).std(ddof=0).to_numpy()
            high=z.adj_high.rolling(250,min_periods=120).max().to_numpy();low=z.adj_low.rolling(250,min_periods=120).min().to_numpy()
            b=req[KEY].copy();b['bb_high_gap']=close[pos]/(ma[pos]+2*sd[pos])-1;b['bb_low_gap']=close[pos]/(ma[pos]-2*sd[pos])-1
            b['chung_high52']=close[pos]/high[pos];b['chung_low52']=close[pos]/low[pos];b['chung_month']=req.date.dt.month.to_numpy();b['chung_turnover']=z.turnover_twd.to_numpy(float)[pos]
            enough=pos>=59;w=close[pos[enough,None]-np.arange(59,-1,-1)[None,:]]
            coeff=pywt.wavedec(w,'db4',level=3,axis=1,mode='symmetric')
            for band,a in zip(('cA3','cD3','cD2','cD1'),coeff):
                scale=a.std(axis=1);stdsafe=scale>1e-12
                st={'energy':np.sum(a*a,axis=1),'std':scale,'skew':np.where(stdsafe,skew(a,axis=1,bias=True),0),'kurt':np.where(stdsafe,kurtosis(a,axis=1,bias=True,fisher=True),0)}
                for stat,v in st.items():
                    vv=np.full(len(pos),np.nan);vv[enough]=v;
                    if stat=='energy':vv=vv/z.adj_factor.to_numpy(float)[pos]**2
                    elif stat=='std':vv=vv/z.adj_factor.to_numpy(float)[pos]
                    b[f'chung_{band}_{stat}']=vv
            ok=pos>=99
            if ok.any():
                ww=raw[pos[ok,None]-np.arange(99,-1,-1)[None,:]].copy()
                good=np.isfinite(ww).all(axis=(1,2))&(ww[...,:4]>0).all(axis=(1,2))&(ww[...,4]>=0).all(axis=1)
                pp=np.flatnonzero(ok)[good];ww=ww[good];ww[...,:4]=ww[...,:4]/ww[:,-1:,3:4]-1;vv=np.log1p(ww[...,4]);ww[...,4]=vv-vv.mean(axis=1,keepdims=True);seq[req.rowid.to_numpy()[pp]]=ww.astype('float32')
            blocks.append(b)
        ex=pd.concat(blocks,ignore_index=True);f=f.merge(ex,on=KEY,validate='one_to_one');pieces.append(f)
        print('Feature batch',off//120+1,'targets',len(at),flush=True)
    seq.flush()
    f=pd.concat(pieces,ignore_index=True).merge(breadth,on='date',how='left',validate='many_to_one').merge(market,on='date',how='left',validate='many_to_one')
    columns=KEY+['rowid']+list(dict.fromkeys(COLS+CAND+P22));f=f[columns].replace([np.inf,-np.inf],np.nan).sort_values(KEY).reset_index(drop=True)
    assert len(f)==len(target) and len(P22)==22
    ref=pd.read_parquet(c.RUN/'features.parquet',columns=KEY+COLS);n,badcols=c.equality(f,ref,COLS);assert n==len(main) and not badcols,(n,badcols)
    for name,d in [('main',main),('kang',kang),('chung',chung)]:
        if name in ('main','kang'):
            yes=d.seq_ok.fillna(False) if name=='main' else np.ones(len(d),bool)
            ii=d.loc[yes,KEY].merge(f[KEY+['rowid']],on=KEY,validate='one_to_one').rowid.to_numpy();assert np.isfinite(seq[ii]).all()
    f.to_parquet(R/'features.parquet',index=False)
    dump(H/'cohort_audit.json',{'source':'7ccd418','fingerprint':c.FP,'prices':len(px),'features_rows':len(f),'main':len(main),'main_complete100':int(main.seq_ok.sum()),'kang_daily_sample':len(kang),'chung_stock_quarters':len(chung),'full_market_breadth':True,'event225_columns_equal_existing_snapshot':n,'nan_history_preserved':True,'wavelet_price_scale':'as known at prediction date; remove subsequent corporate-action multiplier','quarter_dates':[str(x.date()) for x in qs]})
    print('Prepared all comparison panels',flush=True)
if __name__=='__main__':prepare()
