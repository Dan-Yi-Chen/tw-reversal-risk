"""Evaluate all predeclared comparisons, retaining every method and all negative results."""
from __future__ import annotations
import sys,json,itertools
sys.dont_write_bytecode=True
import fit as f
from prepare import H,R,c,previous,KEY,COLS,P22,dump,save,sha
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,f1_score,balanced_accuracy_score,matthews_corrcoef,precision_score,recall_score,brier_score_loss,roc_curve
from scipy.stats import ks_2samp
NBOOT=1000

def auc(y,p):return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan
def binary(y,p,probability=True):
    y=np.asarray(y,int);p=np.asarray(p,float);top=np.flatnonzero(p>=np.quantile(p,.8));top10=np.argsort(p)[::-1][:max(1,int(len(y)*.1))]
    fp,tp,_=roc_curve(y,p);idx=np.searchsorted(fp,.1);idx=min(idx,len(tp)-1)
    z={'n':len(y),'positive':int(y.sum()),'rate':float(y.mean()),'auroc':auc(y,p),'ap':float(average_precision_score(y,p)),'ks':float(ks_2samp(p[y==1],p[y==0]).statistic) if y.min()!=y.max() else np.nan,'top20':float(y[top].mean()),'top20_n':len(top),'top20_fraction':len(top)/len(y),'lift10':float(y[top10].mean()/y.mean()) if y.mean() else np.nan,'recall_fpr10_author':float(tp[idx]),'recall_fpr10_conservative':float(tp[fp<=.1].max())}
    if probability:
        d=p>=.5;z.update(accuracy=float(accuracy_score(y,d)),precision=float(precision_score(y,d,zero_division=0)),recall=float(recall_score(y,d,zero_division=0)),f1=float(f1_score(y,d,zero_division=0)),mcc=float(matthews_corrcoef(y,d)),balanced_accuracy=float(balanced_accuracy_score(y,d)),brier=float(brier_score_loss(y,p)))
    return z

def multiclass(y,p):
    y=np.asarray(y,int);cl=[auc(y==k,p[:,k]) for k in range(3)];hit=y!=2;ds=p[hit,1]/np.maximum(p[hit,0]+p[hit,1],1e-15)
    return {'n':len(y),'take_profit':int((y==0).sum()),'stop_loss':int((y==1).sum()),'timeout':int((y==2).sum()),'weighted_auc':float(np.dot(np.bincount(y,minlength=3)/len(y),cl)),'macro_auc':float(np.nanmean(cl)),'macro_f1':float(f1_score(y,p.argmax(1),average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,p.argmax(1),average='weighted',zero_division=0)),'accuracy':float(accuracy_score(y,p.argmax(1))),'mcc':float(matthews_corrcoef(y,p.argmax(1))),'macro_ap':float(np.mean([average_precision_score(y==k,p[:,k]) for k in range(3)])),'timeout_auc':cl[2],'direction_auc':auc(y[hit]==1,ds),'hit_n':int(hit.sum())}

def calendar():
    m=c.load_market(end=c.END);return pd.DatetimeIndex(sorted(m.loc[m.series.eq('TAIEX'),'date'].unique()))
def draws(frame,cal):
    yearly=[]
    for yr in sorted(frame.date.dt.year.unique()):
        d=cal[(cal.year==yr)&(cal>=frame.date.min())&(cal<=frame.date.max())];pos=d.get_indexer(frame.date);groups=[np.flatnonzero(pos==i) for i in range(len(d))];yearly.append(groups)
    rng=np.random.default_rng(20261120)
    for _ in range(NBOOT):
        out=[]
        for g in yearly:
            n=len(g);st=rng.integers(0,n,int(np.ceil(n/20)));ii=((st[:,None]+np.arange(20))%n).ravel()[:n];out.extend(g[i] for i in ii)
        yield np.concatenate(out)

def read_task(task,names):
    out={};base=None
    for name in names:
        prefix=''
        p=pd.read_parquet(R/f'{prefix}{task}_{name}_predictions.parquet').sort_values(KEY).reset_index(drop=True)
        if base is None:base=p[KEY+['y']].copy()
        assert p[KEY+['y']].equals(base),(task,name)
        out[name]=p[[x for x in p if x.startswith('p') and x[1:].isdigit()]].to_numpy(float)
    return base,out

def main_metrics():
    f.check();d,ps=read_task('main',f.MAINMODELS);rows=[]
    for name,p in ps.items():
        for period,g in [('pooled',d)]+[(str(y),d.loc[d.date.dt.year.eq(y)]) for y in (2024,2025,2026)]:rows.append({'model':name,'period':period,**binary(g.y,p[g.index,1])})
    save('main_metrics.csv',rows)
    # Frozen full225 result and the same frozen scores restricted to the matched test cohort.
    gold=pd.read_parquet(previous.R/'main_test.parquet').sort_values(KEY).reset_index(drop=True)
    matched=d.merge(gold[KEY+['score']],on=KEY,validate='one_to_one');save('formal225_context.csv',[{'sample':'formal_full12501',**binary(gold.y,gold.score)},{'sample':'formal_model_on_matched12250',**binary(matched.y,matched.score)}])
    y=d.y.to_numpy(int);boot={name:[] for name in ps};diff={name:[] for name in ps if name!='XGBoost225'}
    for idx in draws(d,calendar()):
        for name,p in ps.items():boot[name].append(auc(y[idx],p[idx,1]))
        for name in diff:diff[name].append(boot['XGBoost225'][-1]-boot[name][-1])
    ci=[]
    for name,values in boot.items():ci.append({'metric':'auroc','comparison':name,'estimate':auc(y,ps[name][:,1]),'lo':np.quantile(values,.025),'hi':np.quantile(values,.975)})
    for name,values in diff.items():ci.append({'metric':'auroc_difference','comparison':'XGBoost225_minus_'+name,'estimate':auc(y,ps['XGBoost225'][:,1])-auc(y,ps[name][:,1]),'lo':np.quantile(values,.025),'hi':np.quantile(values,.975)})
    save('main_intervals.csv',ci);print('Main matched comparisons evaluated',flush=True)

def kang_metrics():
    f.check();names=['XGBoost225','LightGBM225','Kang_XGBoost12','Kang_LSTM100'];d,ps=read_task('kang',names);rows=[]
    for name,p in ps.items():
        for period,g in [('pooled',d)]+[(str(y),d.loc[d.date.dt.year.eq(y)]) for y in (2024,2025,2026)]:rows.append({'model':name,'period':period,**multiclass(g.y,p[g.index])})
    save('kang_metrics.csv',rows)
    y=d.y.to_numpy(int);metrics=['weighted_auc','macro_f1','direction_auc'];boots={(name,m):[] for name in names for m in metrics};diffs={(name,m):[] for name in names[1:] for m in metrics}
    for idx in draws(d,calendar()):
        yi=y[idx]
        for name,p in ps.items():
            q=p[idx];per=[auc(yi==k,q[:,k]) for k in range(3)];hit=yi!=2;z={'weighted_auc':np.dot(np.bincount(yi,minlength=3)/len(yi),per),'macro_f1':f1_score(yi,q.argmax(1),average='macro',zero_division=0),'direction_auc':auc(yi[hit]==1,q[hit,1]/np.maximum(q[hit,0]+q[hit,1],1e-15))}
            for m in metrics:boots[(name,m)].append(z[m])
        for name,m in diffs:diffs[(name,m)].append(boots[('XGBoost225',m)][-1]-boots[(name,m)][-1])
    ci=[];points={n:multiclass(y,p) for n,p in ps.items()}
    for (name,m),v in boots.items():ci.append({'metric':m,'comparison':name,'estimate':points[name][m],'lo':np.quantile(v,.025),'hi':np.quantile(v,.975)})
    for (name,m),v in diffs.items():ci.append({'metric':m+'_difference','comparison':'XGBoost225_minus_'+name,'estimate':points['XGBoost225'][m]-points[name][m],'lo':np.quantile(v,.025),'hi':np.quantile(v,.975)})
    save('kang_intervals.csv',ci);print('Kang native-task comparisons evaluated',flush=True)

def chung_metrics():
    f.check();data=f.panel('chung');folds=json.loads((H/'chung_folds.json').read_text());rows=[]
    for fold in folds:
        k=fold['fold'];base=None
        for name in f.CHUNGMODELS:
            prefix=''
            p=pd.read_parquet(R/f'{prefix}chung_{k}_{name}_predictions.parquet').sort_values(KEY).reset_index(drop=True)
            if base is None:base=p
            else:assert p[KEY+['y']].equals(base[KEY+['y']])
            rows.append({'model':name,'fold':k,'date':fold['test_date'],**binary(p.y,p.p1)})
        tr=data.loc[data.qi.between(*fold['train'])&data.label_end.lt(fold['validation_start'])];sign=1 if auc(tr.y,tr.rvol60)>=.5 else -1
        rows.append({'model':'rvol60_rule','fold':k,'date':fold['test_date'],**binary(base.y,sign*base.rvol60,False)})
    table=pd.DataFrame(rows);save('chung_fold_metrics.csv',rows);summary=[]
    keys=['auroc','ap','ks','brier','lift10','recall_fpr10_author','recall_fpr10_conservative']
    for scope,t in [('all10folds',table),('test_dates2024plus',table.loc[table.date.ge('2024-01-01')])]:
        for name,g in t.groupby('model'):
            z={'scope':scope,'model':name,'folds':len(g),'valid_auc_folds':int(g.auroc.notna().sum()),'total_events':int(g.n.sum()),'total_positive':int(g.positive.sum()),'auc_std':float(g.auroc.std(ddof=0))}
            for key in keys:z[key]=float(g[key].mean())
            summary.append(z)
    save('chung_summary.csv',summary)
    # Paired resampling of the ten quarterly test dates, using equal-fold averages.
    rng=np.random.default_rng(20261120);wide=table.pivot(index='fold',columns='model',values='auroc');inds=rng.integers(0,len(wide),size=(NBOOT,len(wide)));ci=[]
    for name in wide:
        v=wide[name].to_numpy();b=np.nanmean(v[inds],axis=1);ci.append({'metric':'mean_fold_auroc','comparison':name,'estimate':np.nanmean(v),'lo':np.quantile(b,.025),'hi':np.quantile(b,.975),'valid_folds':int(np.isfinite(v).sum())})
        if name!='XGBoost225':
            delta=wide['XGBoost225'].to_numpy()-v;b=np.nanmean(delta[inds],axis=1);ci.append({'metric':'mean_fold_auroc_difference','comparison':'XGBoost225_minus_'+name,'estimate':np.nanmean(delta),'lo':np.quantile(b,.025),'hi':np.quantile(b,.975),'valid_folds':int(np.isfinite(delta).sum())})
    delta=(wide['Chung_CatBoost225']-wide['Chung_CatBoostP22']).to_numpy();b=np.nanmean(delta[inds],axis=1);ci.append({'metric':'mean_fold_auroc_difference','comparison':'Chung_CatBoost225_minus_P22','estimate':np.nanmean(delta),'lo':np.quantile(b,.025),'hi':np.quantile(b,.975),'valid_folds':int(np.isfinite(delta).sum())})
    save('chung_intervals.csv',ci);print('Chung native-task comparisons evaluated',flush=True)

if __name__=='__main__':
    stage=sys.argv[1];{'main':main_metrics,'kang':kang_metrics,'chung':chung_metrics}[stage]()
