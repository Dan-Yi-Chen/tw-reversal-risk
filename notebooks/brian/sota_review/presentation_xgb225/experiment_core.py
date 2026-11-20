"""Portable experiment helpers. TWDATA_HOME points to data; TWR_SOURCE pins feature code."""
from pathlib import Path
import os,sys,json,hashlib
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;REPO=H.parents[3];SOURCE=Path(os.environ.get('TWR_SOURCE',str(REPO)));RUN=Path(os.environ.get('XGB225_RUN_DIR',str(H.parents[1]/'_archive/presentation_xgb225')))
for v in os.environ.get('TWRISK_DEP_PATHS','').split(os.pathsep):
 if v:sys.path.insert(0,v)
sys.path.insert(0,str(SOURCE/'src'));sys.path.insert(0,str(SOURCE/'notebooks/danny'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,precision_score,recall_score,f1_score,balanced_accuracy_score,matthews_corrcoef,brier_score_loss
from twdata import load_prices,load_market
from twdata.share import fingerprint
from twrisk.features import technical_features,margin_features,FEATURES,MARGIN_FEATURES
from twrisk.features.dynamics import FROZEN_66,DYNAMICS_FEATURES,STOCK_DYNAMICS,BREADTH_LEVEL,BREADTH_FEATURES,stock_dynamics,breadth_by_date
from xgboost import XGBClassifier
KEY=['code','date'];BASE=list(FROZEN_66);TECH=[v for v in BASE if v in FEATURES];MARGIN=[v for v in BASE if v in MARGIN_FEATURES];COLS225=BASE+list(DYNAMICS_FEATURES);SEEDS=(0,1,2);FP='e0d7b104ee98';END=pd.Timestamp('2026-11-16');NBOOT=1000
assert len(TECH)==56 and len(MARGIN)==10 and len(COLS225)==225
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def protected():return {str(p.relative_to(SOURCE)):sha(p) for d in (SOURCE/'src',SOURCE/'notebooks/danny') for p in sorted(d.rglob('*.py'))}
def fit_model(train,score,cols):
 return np.mean([XGBClassifier(n_estimators=300,learning_rate=.03,max_depth=4,min_child_weight=50,subsample=.8,colsample_bytree=.7,reg_lambda=1,tree_method='hist',random_state=s,n_jobs=2).fit(train[cols],train.y.astype(int)).predict_proba(score[cols])[:,1] for s in SEEDS],axis=0)


def build_features(px, mk, keys, calendar=None, announce=True):
    # Global breadth must use every stock, while individual-stock features can be batched.
    breadth = breadth_by_date(px, market=mk).reset_index()
    codes = list(keys.code.unique())
    positions = pd.Categorical(px.code, categories=codes).codes
    pieces = []
    for offset in range(0, len(codes), 140):
        q = px.loc[(positions >= offset) & (positions < offset + 140)]
        target = keys.loc[keys.code.isin(codes[offset:offset+140])]
        tech = technical_features(q)
        marg = margin_features(q)
        raw = (target.merge(tech[KEY+TECH],on=KEY,how='left',validate='one_to_one')
               .merge(marg[KEY+MARGIN],on=KEY,how='left',validate='one_to_one'))
        dynamics = stock_dynamics(q, at=target, tech=tech, margin=marg)
        pieces.append(raw.merge(dynamics,on=KEY,validate='one_to_one'))
        if announce:
            print(f'Original feature batch {offset//140+1}: {len(q):,} prices, {len(target):,} events',flush=True)
    out=pd.concat(pieces,ignore_index=True).merge(breadth,on='date',how='left',validate='many_to_one')
    out=keys.merge(out,on=KEY,validate='one_to_one')[KEY+COLS225]
    assert not np.isinf(out[COLS225].to_numpy(float)).any(), 'Original output contains infinite values.'
    return out

def equality(a, b, columns):
    joined = a.merge(b, on=KEY, suffixes=('_a','_b'), validate='one_to_one')
    bad=[]
    for c in columns:
        same=np.isclose(joined[c+'_a'], joined[c+'_b'], rtol=1e-9, atol=1e-11, equal_nan=True)
        if not same.all():
            bad.append({'column':c, 'different':int((~same).sum())})
    return len(joined),bad

def within_day(frame,score):
    g=pd.DataFrame({'date':frame.date.to_numpy(),'y':frame.y.to_numpy(int),'s':np.asarray(score)})
    ranks=g.groupby('date').s.rank()
    day=g.assign(r=ranks*g.y).groupby('date').agg(n=('y','size'),p=('y','sum'),r=('r','sum'))
    num=day.r-day.p*(day.p+1)/2
    den=day.p*(day.n-day.p)
    return float(num.sum()/den.sum())

def point(frame,arm):
    y=frame.y.to_numpy(int);s=frame[arm].to_numpy(float);p=s>=.5
    top=s>=np.quantile(s,.8)
    return {'n':len(y),'reversal_rate':float(y.mean()),'auroc':float(roc_auc_score(y,s)),
        'ap':float(average_precision_score(y,s)),'accuracy':float(accuracy_score(y,p)),
        'precision':float(precision_score(y,p,zero_division=0)),
        'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),
        'mcc':float(matthews_corrcoef(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),
        'top20':float(y[top].mean()),'top20_n':int(top.sum()),'top20_reversals':int(y[top].sum()),
        'same_day_auroc':within_day(frame,s),'brier':float(brier_score_loss(y,s)),
        'predicted_reversal_fraction':float(p.mean())}

def draws(frame,calendar,block):
    rng=np.random.default_rng(20261120)
    if block==1:
        position,dates=pd.factorize(frame.date)
        buckets=[np.flatnonzero(position==i) for i in range(len(dates))]
        for _ in range(NBOOT):
            yield np.concatenate([buckets[i] for i in rng.integers(0,len(buckets),len(buckets))])
    else:
        strata=[]
        for yr in sorted(frame.date.dt.year.unique()):
            cal=calendar[(calendar.year==yr)&(calendar>=frame.date.min())&(calendar<=frame.date.max())]
            pos=cal.get_indexer(frame.date)
            assert (pos[frame.date.dt.year.eq(yr)]>=0).all()
            strata.append([np.flatnonzero(pos==i) for i in range(len(cal))])
        for _ in range(NBOOT):
            chunks=[]
            for buckets in strata:
                size=len(buckets)
                starts=rng.integers(0,size,int(np.ceil(size/block)))
                positions=((starts[:,None]+np.arange(block))%size).ravel()[:size]
                chunks.extend(buckets[i] for i in positions)
            yield np.concatenate(chunks)
