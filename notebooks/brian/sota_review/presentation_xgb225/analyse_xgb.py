"""Reanalysis for the 225-feature final presentation. All outputs stay in Brian."""
from __future__ import annotations
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parents[1]
import experiment_core as c
import argparse,json,time,hashlib
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,brier_score_loss
from sklearn.linear_model import LogisticRegression
from twrisk.labels import MAIN,find_events,make_labels,_prepare
from twrisk.splits import walk_forward,final_split
from twrisk.features import FEATURES,MARGIN_FEATURES
from twrisk.features.market import market_by_date,MARKET_FEATURES
from twrisk.features.dynamics import STOCK_DYNAMICS,BREADTH_LEVEL,BREADTH_FEATURES
from model_zoo import MODELS
R=c.RUN
KEY=c.KEY
COLS=list(c.COLS225)
YEARS=(2021,2022,2023)
SEEDS=(0,1,2)
NBOOT=1000
MAINNAME='XGBoost225'

def save(name,rows):
    pd.DataFrame(rows).to_csv(H/name,index=False)

def dump(path,obj):
    c.dump(path,obj)

def freeze():
 R.mkdir(parents=True,exist_ok=True);assert not (H/'protocol.json').exists();assert c.fingerprint()==c.FP
 dump(H/'protocol.json',{'frozen_at':datetime.now().astimezone().isoformat(timespec='seconds'),'main_model':'XGBoost225','feature_source_commit':'7ccd418','data_fingerprint':c.FP,'main_features':COLS,'params':make('XGBoost',0).get_params(),'seeds':SEEDS,'development':'2016-2023; OOF2021/2022/2023,9244events; prior2019/2020 OOF only for threshold selection','final':'train21259 label_end<2024; test12501 mature2024-2026; last event2026-10-15','selection_history':'User adopted XGBoost after historical model results were visible. No new feature, label or hyperparameter selection based on test scores; not an untouched model-selection holdout.','thresholds':'prior two OOF years; no test threshold optimization','shap':'native XGBoost TreeSHAP pred_contribs=True; mean3 logodds explanations; additivity tolerance2e-5','comparisons':'same225 baseline models and all predeclared feature ablations; grids development only; Taiwan paper transfers declared separately','protected_sources':c.protected(),'code_sha':{x:c.sha(H/x) for x in ['analyse_xgb.py','experiment_core.py']}});print('Frozen XGBoost225 analyses',flush=True)

def check():
 p=json.loads((H/'protocol.json').read_text(encoding='utf8'));assert p['protected_sources']==c.protected();assert p['code_sha']=={n:c.sha(H/n) for n in p['code_sha']};assert c.fingerprint()==c.FP

def load():
    check()
    if (R/'panel.parquet').exists():
        return pd.read_parquet(R/'panel.parquet')
    px=c.load_prices(end=c.END,adjust=True,with_margin=True)
    ev=find_events(px)
    lab=make_labels(px,MAIN,at=ev,include_holdout=True).dropna(subset=['y'])
    feature_path=R/'features.parquet'
    if not feature_path.exists():c.build_features(px,c.load_market(end=c.END),ev[KEY]).to_parquet(feature_path,index=False)
    feats=pd.read_parquet(feature_path)
    data=lab.merge(feats,on=KEY,validate='one_to_one').merge(ev[KEY+['first_drop']],on=KEY,validate='one_to_one')
    assert len(data)==33999
    tr,te=final_split(data)
    assert tr.sum()==21259 and te.sum()==12501
    mk=c.load_market(end=c.END)
    ext=market_by_date(pd.DatetimeIndex(px.date.unique()),mk)
    data=data.merge(ext,on='date',how='left',validate='many_to_one')
    d=_prepare(px).merge(px[KEY+['adj_open']],on=KEY,how='left',validate='one_to_one')
    key=d[KEY].reset_index().rename(columns={'index':'row'})
    data=data.merge(key,on=KEY,how='left',validate='one_to_one')
    ri=data.row.to_numpy(int)
    assert (d._left.to_numpy()[ri]>=20).all()
    data['hold_ret']=d.adj_close.to_numpy(float)[ri+20]/d.adj_open.to_numpy(float)[ri+1]-1
    assert (d.code.to_numpy()[ri+20]==data.code.to_numpy()).all()
    assert data.hold_ret.notna().mean()>.99
    data.to_parquet(R/'panel.parquet',index=False)
    dump(R/'cohort.json',{'rows':len(data),'train':int(tr.sum()),'test':int(te.sum()),'source_features_sha':c.sha(c.RUN/'features.parquet')})
    return data

def make(kind,seed):
    factory=MODELS[kind][0]
    model=factory(seed)
    if kind=='CatBoost': model.set_params(thread_count=2)
    elif kind!='邏輯迴歸': model.set_params(n_jobs=2)
    return model

def train_scores(kind,train,valid,cols,*,explain=False,tag=None):
    seeds=MODELS[kind][1]
    preds=[];contrib=[];raw=[]
    for seed in seeds:
        model=make(kind,seed).fit(train[cols],train.y.astype(int))
        preds.append(model.predict_proba(valid[cols])[:,1])
        if explain:
            from xgboost import DMatrix
            z=model.get_booster().predict(DMatrix(valid[cols]),pred_contribs=True).astype('float64')
            v=model.predict(valid[cols],output_margin=True).astype('float64')
            assert np.allclose(z.sum(axis=1),v,atol=2e-5,rtol=1e-6)
            contrib.append(z);raw.append(v)
        if tag and kind=='XGBoost':
            model.save_model(str(R/f'{tag}_seed{seed}.json'))
    scores=np.mean(preds,axis=0)
    return scores,np.asarray(preds),np.mean(contrib,axis=0) if contrib else None,np.mean(raw,axis=0) if raw else None

def basic(frame,score):
    return c.point(frame.assign(score=score),'score')

def folds(data,years=YEARS):
    return {int(n[-4:]):(data.loc[tr],data.loc[va]) for n,tr,va in walk_forward(data,valid_years=years)}

def main_models():
    data=load();ff=folds(data,(2019,2020,2021,2022,2023))
    tr,te=final_split(data)
    jobs=[(str(y),a,b) for y,(a,b) in ff.items()]+[('test',data.loc[tr],data.loc[te])]
    outputs=[];seedrows=[]
    def job(x):
        tag,train,valid=x
        path=R/f'main_{tag}.parquet'
        if path.exists():
            return tag,pd.read_parquet(path)
        explain=tag in ('2021','2022','2023')
        score,seeds,sv,raw=train_scores('XGBoost',train,valid,COLS,explain=explain,tag='main_'+tag)
        head=valid[KEY+['y','label_end','outcome','first_drop','hold_ret']].copy()
        head['score']=score
        for j,s in enumerate(SEEDS): head[f'seed{s}']=seeds[j]
        head['train_rate']=train.y.mean()
        head['rule_score']=(1 if roc_auc_score(train.y,train.first_drop)>=.5 else -1)*valid.first_drop
        head.to_parquet(path,index=False)
        if explain:
            sh=pd.DataFrame(sv,columns=['shap_'+x for x in COLS]+['shap_base'],index=valid.index)
            v=pd.concat([head,valid[COLS],sh],axis=1).assign(year=int(tag),raw_mean=raw)
            v.to_parquet(R/f'shap_{tag}.parquet',index=False)
        print('Main225 OOF/test',tag,round(roc_auc_score(valid.y,score),6),flush=True)
        return tag,head
    with ThreadPoolExecutor(max_workers=3) as pool:
        for tag,head in pool.map(job,jobs):
            for s in SEEDS:
                seedrows.append({'period':tag,'seed':s,'auroc':roc_auc_score(head.y,head[f'seed{s}'])})
            if tag!='test': head=head.assign(year=int(tag));outputs.append(head)
    oof=pd.concat(outputs,ignore_index=True)
    oof.to_parquet(R/'oof_2019_2023.parquet',index=False)
    save('seed_metrics.csv',seedrows)
    test=pd.read_parquet(R/'main_test.parquet')
    expected=0.5781696580091734
    assert abs(roc_auc_score(test.y,test.score)-expected)<1e-9,roc_auc_score(test.y,test.score)
    return oof

def classification(y,p):
    return {'predicted_reversal':p.mean(),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),
       'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),
       'f1':f1_score(y,p,zero_division=0),'mcc':matthews_corrcoef(y,p)}

def threshold_analysis():
    check();oof=pd.read_parquet(R/'oof_2019_2023.parquet')
    data=load();ff=folds(data)
    pred=[];thresholds=[];briers=[]
    for year in YEARS:
        inner=oof.loc[oof.year.isin((year-2,year-1))&oof.label_end.lt(pd.Timestamp(f'{year}-01-01'))]
        outer=oof.loc[oof.year.eq(year)].copy()
        cand=np.percentile(inner.score,np.arange(1,100))
        best=float(cand[np.argmax([balanced_accuracy_score(inner.y,inner.score.ge(x)) for x in cand])])
        t20=float(np.percentile(inner.score,80)); cuts=np.percentile(inner.score,np.arange(10,100,10))
        outer['pred05']=outer.score.ge(.5).astype(int)
        outer['pred_selected']=outer.score.ge(best).astype(int)
        outer['pred_prior20']=outer.score.ge(t20).astype(int)
        # Use target fold's rule direction for both historical scores and the target year.
        tr=ff[year][0];sign=1 if roc_auc_score(tr.y,tr.first_drop)>=.5 else -1
        rc=sign*inner.first_drop.to_numpy()
        cand_rule=np.percentile(rc,np.arange(1,100))
        best_rule=float(cand_rule[np.argmax([balanced_accuracy_score(inner.y,rc>=x) for x in cand_rule])])
        outer['pred_rule']=(sign*outer.first_drop>=best_rule).astype(int)
        outer['bin']=np.searchsorted(cuts,outer.score,side='right')+1
        logit=lambda s: np.log(np.clip(s,1e-6,1-1e-6)/(1-np.clip(s,1e-6,1-1e-6)))
        pl=LogisticRegression(C=1e6,max_iter=1000).fit(logit(inner.score).to_numpy()[:,None],inner.y)
        outer['platt']=pl.predict_proba(logit(outer.score).to_numpy()[:,None])[:,1]
        briers.append({'year':year,'raw':brier_score_loss(outer.y,outer.score),'platt':brier_score_loss(outer.y,outer.platt),
                       'train_rate_baseline':brier_score_loss(outer.y,np.full(len(outer),tr.y.mean()))})
        thresholds.append({'year':year,'selected':best,'prior80':t20,'rule':best_rule,'inner_n':len(inner),
                           'inner_max_label_end':str(inner.label_end.max().date())})
        pred.append(outer)
    p=pd.concat(pred,ignore_index=True);assert len(p)==9244
    p.to_parquet(R/'threshold_decile_events.parquet',index=False)
    save('thresholds.csv',thresholds);save('calibration.csv',briers)
    cls=[]
    for period,g in [('pooled',p),*[(str(y),g) for y,g in p.groupby('year')]]:
        for arm,col in [('Always reversal',None),('First-decline rule','pred_rule'),('Threshold 0.5','pred05'),
                        ('Prior-selected threshold','pred_selected'),('Prior 80th-percentile threshold','pred_prior20')]:
            pp=np.ones(len(g),int) if col is None else g[col].to_numpy()
            cls.append({'period':period,'method':arm,**classification(g.y,pp)})
    save('classification.csv',cls)
    def row(g):
        return {'n':len(g),'reversal_rate':g.y.mean(),'fell_first':g.outcome.eq('fell_first').mean(),
                'rose_first':g.outcome.eq('rose_first').mean(),'neither':g.outcome.astype(str).str.startswith('neither').mean(),
                'return_mean':g.hold_ret.mean(),'return_median':g.hold_ret.median(),'score_mean':g.score.mean()}
    dec=[]
    for period,g in [('pooled',p),*[(str(y),g) for y,g in p.groupby('year')]]:
        for name,sub in [('highest9-10',g[g.bin>=9]),('lowest1-2',g[g.bin<=2]),('all',g)]:
            dec.append({'period':period,'group':name,**row(sub)})
        if period=='pooled':
            for k,sub in g.groupby('bin'): dec.append({'period':period,'group':str(k),**row(sub)})
    save('deciles.csv',dec)
    calendar=pd.DatetimeIndex(c.load_market('TAIEX',end=c.END).date).sort_values()
    y=p.y.to_numpy(int);pred=p.pred_selected.to_numpy();top=p.bin.to_numpy()>=9;bottom=p.bin.to_numpy()<=2
    fell=p.outcome.eq('fell_first').to_numpy();ret=p.hold_ret.to_numpy()
    def vals(ix):
        hi=ix[top[ix]];lo=ix[bottom[ix]]
        return [matthews_corrcoef(y[ix],pred[ix]),balanced_accuracy_score(y[ix],pred[ix]),
           y[hi].mean()-y[lo].mean(),fell[hi].mean()-fell[lo].mean(),ret[hi].mean()-ret[lo].mean()]
    observed=vals(np.arange(len(p)));bs=[]
    for ix in c.draws(p,calendar,20): bs.append(vals(ix))
    lo,hi=np.quantile(bs,[.025,.975],axis=0)
    save('threshold_decile_intervals.csv',[{'metric':name,'estimate':observed[j],'lo':lo[j],'hi':hi[j]} for j,name in enumerate(
       ['selected_mcc','selected_balanced_accuracy','top_minus_bottom_reversal','top_minus_bottom_fell','top_minus_bottom_return'])])
    print('225 thresholds, calibration and risk bins finished',flush=True)

def model_comparison():
 data=load();ff=folds(data);tr,te=final_split(data);targets=[(str(y),a,b) for y,(a,b) in ff.items()]+[('test',data.loc[tr],data.loc[te])];rows=[]
 slugs={'LightGBM':'lgb','邏輯迴歸':'logistic','隨機森林':'rf','CatBoost':'cat'}
 for kind in MODELS:
  for tag,train,valid in targets:
   path=R/f'main_{tag}.parquet' if kind=='XGBoost' else R/f'model_{slugs[kind]}_{tag}.parquet'
   if path.exists():q=pd.read_parquet(path);score=valid[KEY].merge(q[KEY+['score']],on=KEY,validate='one_to_one').score.to_numpy()
   else:score,*_=train_scores(kind,train,valid,COLS);valid[KEY+['y','label_end']].assign(score=score).to_parquet(path,index=False)
   rows.append({'model':kind,'period':tag,**basic(valid,score)})
 save('model_metrics.csv',rows)

def ablations():
    data=load();ff=folds(data);tr,te=final_split(data)
    margin_family=[x for x in COLS if (x[:-3] if x.endswith(('_d5','_a5')) else x) in MARGIN_FEATURES]
    assert len(margin_family)==30
    arms={'base66':c.BASE,'breadth75':c.BASE+list(BREADTH_LEVEL),'breadth93':c.BASE+list(BREADTH_FEATURES),
          'stock198':c.BASE+list(STOCK_DYNAMICS),'no_margin195':[x for x in COLS if x not in margin_family],
          'international234':COLS+list(MARKET_FEATURES)}
    targets=[(str(y),a,b) for y,(a,b) in ff.items()]+[('test',data.loc[tr],data.loc[te])]
    jobs=[(arm,cols,*t) for arm,cols in arms.items() for t in targets if not(arm=='international234' and t[0]=='test')]
    def job(x):
        arm,cols,tag,train,valid=x;path=R/f'ablation_{arm}_{tag}.parquet'
        if path.exists():s=pd.read_parquet(path).score.to_numpy()
        else:
            s=c.fit_model(train,valid,cols)
            valid[KEY+['y','label_end']].assign(score=s).to_parquet(path,index=False)
        print('Ablation225',arm,tag,round(roc_auc_score(valid.y,s),5),flush=True)
        return {'arm':arm,'columns':len(cols),'period':tag,**basic(valid,s)}
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(job,jobs):rows.append(row)
    for tag,_,valid in targets:
        q=pd.read_parquet(R/f'main_{tag}.parquet')
        s=valid[KEY].merge(q[KEY+['score']],on=KEY,validate='one_to_one').score.to_numpy()
        rows.append({'arm':'main225','columns':225,'period':tag,**basic(valid,s)})
    save('ablation_metrics.csv',rows)

def sensitivity():
    check()
    px=c.load_prices(end=c.END,adjust=True,with_margin=True)
    mk=c.load_market(end=c.END)
    path=R/'sensitivity_features.parquet'
    if path.exists():ft=pd.read_parquet(path)
    else:
        ev=find_events(px,rise=.10)
        ft=c.build_features(px,mk,ev[KEY])
        ft.to_parquet(path,index=False)
        main=pd.read_parquet(c.RUN/'features.parquet')
        n,bad=c.equality(ft,main,COLS);assert n==len(main) and not bad,(n,bad)
    rows=[]
    def job(x):
        rise,horizon,barrier=x
        rule=replace(MAIN,name='225_sensitivity',horizon=horizon,up=barrier,down=barrier)
        labels=make_labels(px,rule,at=find_events(px,rise=rise)).dropna(subset=['y'])
        d=labels[KEY+['y','label_end']].merge(ft,on=KEY,validate='one_to_one')
        vals=[]
        for name,tr,va in walk_forward(d):
            p=c.fit_model(d.loc[tr],d.loc[va],COLS)
            vals.append({'year':int(name[-4:]),'auroc':roc_auc_score(d.loc[va,'y'],p),'n':int(va.sum())})
        out={'rise':rise,'horizon':horizon,'barrier':barrier,'mean_auroc':np.mean([v['auroc'] for v in vals]),
             'events':len(d),'reversal_rate':d.y.mean(),**{f'auroc_{v["year"]}':v['auroc'] for v in vals}}
        print('Grid225',rise,horizon,barrier,round(out['mean_auroc'],5),flush=True)
        return out
    jobs=[(r,h,b) for r in (.10,.15,.20) for h in (10,20,30) for b in (.07,.10,.13)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(job,jobs):rows.append(row)
    save('label_sensitivity.csv',rows)


def shap_analysis():
    check();d=pd.concat([pd.read_parquet(R/f'shap_{y}.parquet') for y in YEARS],ignore_index=True)
    def group(f):
        base=f[:-3] if f.endswith(('_d5','_a5')) else f
        if base in MARGIN_FEATURES:return 'Margin'
        if f.startswith('mkt_'):return 'Market breadth'
        if base.startswith('w_'):return 'Weekly K'
        if FEATURES[base][0].startswith('背離'):return 'Divergence'
        return 'Daily K'
    groups={f:group(f) for f in COLS}
    rows=[]
    for f in COLS:
        row={'feature':f,'group':groups[f],'mean_abs_shap':d['shap_'+f].abs().mean()}
        for y in YEARS:row[f'mean_abs_{y}']=d.loc[d.year.eq(y),'shap_'+f].abs().mean()
        rows.append(row)
    imp=pd.DataFrame(rows).sort_values('mean_abs_shap',ascending=False)
    imp['rank']=np.arange(1,len(imp)+1)
    for y in YEARS:imp[f'rank_{y}']=imp[f'mean_abs_{y}'].rank(ascending=False,method='min').astype(int)
    imp.to_csv(H/'shap_importance.csv',index=False)
    gr=[]
    for name in ['Daily K','Weekly K','Divergence','Margin','Market breadth']:
        members=[f for f in COLS if groups[f]==name]
        v=d[['shap_'+f for f in members]].sum(axis=1)
        gr.append({'group':name,'features':len(members),'mean_abs_sum_shap':v.abs().mean()})
    save('shap_groups.csv',gr)
    directions=[]
    for f in imp.head(15).feature:
        row={'feature':f,'group':groups[f]}
        for tag,subset in [('overall',d),*[(str(y),d.loc[d.year.eq(y)]) for y in YEARS]]:
            good=subset[[f,'shap_'+f]].dropna()
            row[tag]=good[f].corr(good['shap_'+f],method='spearman')
        directions.append(row)
    save('shap_direction.csv',directions)
    correlations=[]
    for a,b in [(2021,2022),(2021,2023),(2022,2023)]:
        correlations.append({'a':a,'b':b,'rank_spearman':imp[f'mean_abs_{a}'].corr(imp[f'mean_abs_{b}'],method='spearman')})
    save('shap_stability.csv',correlations)
    rankcorr=d.score.corr(d.raw_mean,method='spearman')
    assert np.allclose(d[['shap_'+f for f in COLS]+['shap_base']].sum(axis=1),d.raw_mean,atol=2e-5,rtol=1e-6)
    d.to_parquet(R/'shap_dev225.parquet',index=False)
    dump(H/'shap_audit.json',{'events':len(d),'feature_count':225,'logodds_additivity_verified':True,
          'probability_vs_mean_logodds_spearman':rankcorr,'top3':imp.head(3).feature.tolist(),'group_counts':{x['group']:x['features'] for x in gr}})
    print('225 SHAP top3',imp.head(3).feature.tolist(),flush=True)

def intervals():
    check();calendar=pd.DatetimeIndex(c.load_market('TAIEX',end=c.END).date).sort_values()
    test=pd.read_parquet(R/'main_test.parquet');rows=[]
    # Main versus rule, recomputed for each year and pooled.
    groups=[('test_all',test),*[(str(y),g) for y,g in test.groupby(test.date.dt.year)]]
    for period,g in groups:
        y=g.y.to_numpy(int);a=g.rule_score.to_numpy();b=g.score.to_numpy()
        samples=[]
        for ix in c.draws(g,calendar,20):
            samples.append(roc_auc_score(y[ix],b[ix])-roc_auc_score(y[ix],a[ix]))
        lo,hi=np.quantile(samples,[.025,.975])
        rows.append({'analysis':'main_vs_rule','period':period,'estimate':roc_auc_score(y,b)-roc_auc_score(y,a),'lo':lo,'hi':hi})
    # Same 225 inputs: pooled model differences and per-model uncertainty.
    modelnames={'邏輯迴歸':'logistic','隨機森林':'rf','LightGBM':'lgb','CatBoost':'cat'}
    scores={'XGBoost':test.score.to_numpy()}
    for kind,slug in modelnames.items():
        v=pd.read_parquet(R/f'model_{slug}_test.parquet')
        scores[kind]=test[KEY].merge(v[KEY+['score']],on=KEY,validate='one_to_one').score.to_numpy()
    y=test.y.to_numpy(int);bs={kind:[] for kind in scores};ds={kind:[] for kind in scores}
    for ix in c.draws(test,calendar,20):
        a=roc_auc_score(y[ix],scores['XGBoost'][ix])
        for kind,s in scores.items():
            v=roc_auc_score(y[ix],s[ix]);bs[kind].append(v);ds[kind].append(v-a)
    for kind,s in scores.items():
        lo,hi=np.quantile(bs[kind],[.025,.975]);dl,dh=np.quantile(ds[kind],[.025,.975])
        rows.append({'analysis':'model_auc','period':kind,'estimate':roc_auc_score(y,s),'lo':lo,'hi':hi})
        rows.append({'analysis':'model_minus_xgb','period':kind,'estimate':roc_auc_score(y,s)-roc_auc_score(y,scores['XGBoost']),'lo':dl,'hi':dh})
    save('comparison_intervals.csv',rows)
    print('Rule and model paired intervals finished',flush=True)


def verify():
    check()
    required=['classification.csv','thresholds.csv','deciles.csv','threshold_decile_intervals.csv','model_metrics.csv',
      'ablation_metrics.csv','label_sensitivity.csv','shap_importance.csv','shap_direction.csv','comparison_intervals.csv']
    for x in required: assert (H/x).exists(),x
    grid=pd.read_csv(H/'label_sensitivity.csv');assert len(grid)==27
    main=grid.loc[np.isclose(grid.rise,.15)&grid.horizon.eq(20)&np.isclose(grid.barrier,.10)].iloc[0]
    metrics=pd.read_csv(H/'model_metrics.csv');expected=metrics.loc[metrics.model.eq('XGBoost')&metrics.period.ne('test'),'auroc'].mean()
    assert abs(main.mean_auroc-expected)<1e-10,(main.mean_auroc,expected)
    sh=json.loads((H/'shap_audit.json').read_text());assert sh['events']==9244 and sum(sh['group_counts'].values())==225
    assert pd.read_csv(H/'classification.csv').shape[0]==20
    dump(H/'verification.json',{'verified_at':datetime.now().astimezone().isoformat(timespec='seconds'),
       'protected_python_sources_unchanged':len(c.protected()),'grid_main_matches_original225':True,
       'same225_main_scores_reproduced':True,'shap_additivity_and_group_counts':True,
       'outputs_sha256':{f.name:c.sha(f) for f in H.glob('*.csv')}})
    print('Presentation reanalysis verified',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','main_models','threshold_analysis','model_comparison','ablations','sensitivity','shap_analysis','intervals','verify'])
    stage=a.parse_args().stage
    globals()[stage]()
