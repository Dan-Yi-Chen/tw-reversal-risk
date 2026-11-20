"""Frozen 225-feature matched comparisons. Targets and parameters never adapt to test results."""
from __future__ import annotations
import sys,os,json,copy,time
from datetime import datetime
from pathlib import Path
sys.dont_write_bytecode=True
from prepare import H,B,R,c,previous,KEY,COLS,SEEDS,CAND,P22,sha,dump,save
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,f1_score,balanced_accuracy_score,matthews_corrcoef,precision_score,recall_score,brier_score_loss,roc_curve,log_loss
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from concurrent.futures import ThreadPoolExecutor,as_completed
MAX_EPOCHS=30;PATIENCE=5;BATCH=512
MAINMODELS=['XGBoost225','LightGBM225','Kang_XGBoost12','Kang_LSTM100','Chung_CatBoost225','Chung_CatBoostP22']
CHUNGMODELS=['XGBoost225','LightGBM225','Chung_CatBoost225','Chung_CatBoostP22']

def freeze():
    previous.check();assert not (H/'protocol.json').exists()
    protocol={'frozen_at':datetime.now().astimezone().isoformat(timespec='seconds'),'source_commit':'7ccd418','fingerprint':c.FP,'primary':'XGBoost225, fixed300 trees,.03,depth4,minchild50,row.8,col.7,L2=1,hist,seeds0/1/2. User selected the main algorithm after past test results were known; no new search or test-threshold tuning.','tasks':'Main: same complete100-history train20027/test12250. Kang: monthly600 sample, ±9% high/low29validquotes,100history. Chung: ten16/2/1/1 quarter folds, valid60quote MDD>40%; shifted2017Q1-2026Q2.','reference_methods':'Kang XGB12 training-only gain/correlation filter, fixed preset (not70-trial optimized). LSTM100x5,4layers,hidden8,Adam.01 fixed transfer, epoch by2023validation. CatBoost published3 Table5 values plus5000iterations/early1000/42seed/classweight from author code. P22 partial35-feature transfer; prediction-time adjusted wavelets; mean-imputation versus public-author zero-imputation difference retained and disclosed.','models':{'main':MAINMODELS,'kang':['XGBoost225','LightGBM225','Kang_XGBoost12','Kang_LSTM100'],'chung':CHUNGMODELS+['rvol60_rule']},'features':{'225':COLS,'XGB_candidates':CAND,'P22':P22},'data_sha':{x.name:sha(x) for x in R.glob('*.parquet')},'code_sha':{n:sha(H/n) for n in ['prepare.py','fit.py','evaluate.py']},'protected_sources':c.protected(),'reused_control_provenance':json.loads((H/'reused_controls.json').read_text(encoding='utf8'))}
    dump(H/'protocol.json',protocol);print('Frozen XGBoost225 paper transfers',flush=True)

def check():
    p=json.loads((H/'protocol.json').read_text(encoding='utf8'));assert p['protected_sources']==c.protected();assert p['code_sha']=={n:sha(H/n) for n in p['code_sha']}
    assert all(sha(R/n)==v for n,v in p['data_sha'].items());return p

def panel(name):
    check();d=pd.read_parquet(R/f'{name}_rows.parquet');f=pd.read_parquet(R/'features.parquet');return d.merge(f,on=KEY,validate='one_to_one')
def split(d):
    eligible=d.loc[d.seq_ok.fillna(False)].copy() if 'seq_ok' in d else d.copy()
    tr=eligible.loc[eligible.date.lt('2024-01-01')&eligible.label_end.lt('2024-01-01')]
    te=eligible.loc[eligible.date.ge('2024-01-01')]
    inner=tr.loc[tr.date.lt('2023-01-01')&tr.label_end.lt('2023-01-01')]
    va=tr.loc[tr.date.ge('2023-01-01')]
    assert set(tr.code.astype(str)+'/'+tr.date.astype(str)).isdisjoint(set(te.code.astype(str)+'/'+te.date.astype(str)))
    return tr,va,te,inner

def lgb(seed):return previous.make('LightGBM',seed)
def xgb(seed,nclass=2):
    kw={'objective':'multi:softprob','num_class':nclass} if nclass>2 else {'objective':'binary:logistic'}
    return XGBClassifier(n_estimators=300,learning_rate=.03,max_depth=4,min_child_weight=50,subsample=.8,colsample_bytree=.7,reg_lambda=1,tree_method='hist',random_state=seed,n_jobs=2,verbosity=0,**kw)
def select12(tr,nclass):
    m=xgb(0,nclass).fit(tr[CAND],tr.y.astype(int));imp=dict(zip(CAND,m.feature_importances_));cor=tr[CAND].corr(method='spearman').abs();chosen=[]
    for k in sorted(CAND,key=lambda k:(-imp[k],k)):
        if all(not cor.loc[k,j]>.9 for j in chosen):chosen.append(k)
        if len(chosen)==12:return chosen
    raise ValueError('Could not choose12')
def cat(train,iterations=5000,early=True):
    pos=int(train.y.sum());neg=len(train)-pos
    return CatBoostClassifier(iterations=iterations,learning_rate=.015,depth=10,l2_leaf_reg=26.6,random_seed=42,loss_function='Logloss',random_strength=1,bootstrap_type='Bayesian',bagging_temperature=10,eval_metric='AUC',scale_pos_weight=neg/pos if pos else 1,verbose=False,allow_writing_files=False,thread_count=3,**({'early_stopping_rounds':1000,'use_best_model':True} if early else {'use_best_model':False}))
def scaler(tr,va,te,cols):
    s=StandardScaler().fit(tr[cols]);conv=lambda d:np.nan_to_num(s.transform(d[cols]),nan=0,posinf=0,neginf=0);return conv(tr),conv(va),conv(te)

def fit_tree_task(task):
    d=panel(task);tr,va,te,inner=split(d);nclass=2 if task=='main' else 3
    names=['XGBoost225','LightGBM225','Kang_XGBoost12']+(['Chung_CatBoost225','Chung_CatBoostP22'] if task=='main' else [])
    dump(H/f'{task}_cohort.json',{'train':len(tr),'inner_train':len(inner),'validation':len(va),'test':len(te),'test_by_year':{str(k):int(v) for k,v in te.groupby(te.date.dt.year).size().to_dict().items()},'train_class_counts':{str(k):int(v) for k,v in tr.y.value_counts().sort_index().to_dict().items()},'test_class_counts':{str(k):int(v) for k,v in te.y.value_counts().sort_index().to_dict().items()}})
    for name in names:
        dest=R/f'{task}_{name}_predictions.parquet'
        if dest.exists():print('Cached',task,name,flush=True);continue
        meta={'task':task,'model':name,'train':len(tr),'test':len(te)}
        if name=='Kang_XGBoost12':
            cols=select12(tr,nclass);meta['inputs']=cols;p=np.mean([xgb(s,nclass).fit(tr[cols],tr.y.astype(int)).predict_proba(te[cols]) for s in SEEDS],axis=0)
        elif name=='XGBoost225':p=np.mean([xgb(s,nclass).fit(tr[COLS],tr.y.astype(int)).predict_proba(te[COLS]) for s in SEEDS],axis=0)
        elif name=='XGBoost225':p=np.mean([xgb(s).fit(tr[COLS],tr.y.astype(int)).predict_proba(te[COLS])[:,1] for s in SEEDS],axis=0)
        elif name=='LightGBM225':p=np.mean([lgb(s).fit(tr[COLS],tr.y.astype(int)).predict_proba(te[COLS]) for s in SEEDS],axis=0)
        else:
            cols=COLS if name.endswith('225') else P22
            xt,xv,_=scaler(inner,va,te,cols);m=cat(inner).fit(xt,inner.y.astype(int),eval_set=(xv,va.y.astype(int)),verbose=False)
            n=max(1,m.get_best_iteration()+1);meta['best_iterations']=n;meta['initial_fit_iterations']=m.tree_count_;meta['best_validation_auc']=m.get_best_score()['validation']['AUC'];meta['inputs']=cols
            sc=StandardScaler().fit(tr[cols]);x=np.nan_to_num(sc.transform(tr[cols]),nan=0,posinf=0,neginf=0);z=np.nan_to_num(sc.transform(te[cols]),nan=0,posinf=0,neginf=0)
            final=cat(tr,n,early=False).fit(x,tr.y.astype(int),verbose=False);p=final.predict_proba(z)
        out=te[KEY+['y','label_end']].copy()
        for k in range(nclass):out[f'p{k}']=p[:,k]
        out.to_parquet(dest,index=False);dump(H/f'{task}_{name}_training.json',meta);print('Saved frozen predictions',task,name,flush=True)

def fit_lstm_task(task):
    import torch
    from torch import nn
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    if (R/f'{task}_Kang_LSTM100_predictions.parquet').exists():return
    d=panel(task);tr,va,te,inner=split(d);nclass=2 if task=='main' else 3
    seq=np.load(R/'sequences.npy',mmap_mode='r')
    tensor=lambda f:torch.from_numpy(np.array(seq[f.rowid.to_numpy()],dtype=np.float32,copy=True))
    xi,xv=tensor(inner),tensor(va);yi=torch.from_numpy(inner.y.to_numpy(np.int64));yv=va.y.to_numpy(int)
    class Net(nn.Module):
        def __init__(self):super().__init__();self.lstm=nn.LSTM(5,8,num_layers=4,batch_first=True,dropout=0);self.head=nn.Linear(8,nclass)
        def forward(self,x):_,(h,_)=self.lstm(x);return self.head(h[-1])
    def evaluate(m,x):
        m.eval()
        with torch.inference_mode():return np.concatenate([m(v).softmax(1).numpy() for v in x.split(BATCH)])
    def epoch(m,opt,x,y,rng):
        m.train()
        for ii in torch.randperm(len(y),generator=rng).split(BATCH):opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(m(x[ii]),y[ii]);loss.backward();opt.step()
    torch.manual_seed(0);m=Net();opt=torch.optim.Adam(m.parameters(),lr=.01);rng=torch.Generator().manual_seed(20261120);hist=[];best=-1;best_epoch=1
    for e in range(1,MAX_EPOCHS+1):
        epoch(m,opt,xi,yi,rng);pv=evaluate(m,xv);f=f1_score(yv,pv.argmax(1),average='macro',zero_division=0);ll=log_loss(yv,pv,labels=np.arange(nclass));hist.append({'epoch':e,'macro_f1':f,'logloss':ll})
        if f>best+1e-12:best=f;best_epoch=e
        print('LSTM validation',task,e,round(f,5),round(ll,5),flush=True)
        if e-best_epoch>=PATIENCE:break
    del xi,xv,yi,m,opt
    x,xt=tensor(tr),tensor(te);y=torch.from_numpy(tr.y.to_numpy(np.int64));pred=[]
    for seed in SEEDS:
        torch.manual_seed(seed);m=Net();opt=torch.optim.Adam(m.parameters(),lr=.01);rng=torch.Generator().manual_seed(20261120+seed)
        for e in range(1,best_epoch+1):epoch(m,opt,x,y,rng)
        torch.save(m.state_dict(),R/f'{task}_lstm_seed{seed}.pt');pred.append(evaluate(m,xt));print('LSTM frozen',task,'seed',seed,'epochs',best_epoch,flush=True)
    p=np.mean(pred,axis=0);out=te[KEY+['y','label_end']].copy()
    for k in range(nclass):out[f'p{k}']=p[:,k]
    out.to_parquet(R/f'{task}_Kang_LSTM100_predictions.parquet',index=False)
    dump(H/f'{task}_Kang_LSTM100_training.json',{'best_epoch':best_epoch,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'validation_history':hist,'parameters':sum(v.numel() for v in m.parameters()),'train':len(tr),'inner_train':len(inner),'validation':len(va),'test':len(te),'seeds':SEEDS})

def fit_chung():
    d=panel('chung');folds=json.loads((H/'chung_folds.json').read_text());timing=[]
    def job(z):
        fold,name=z;k=fold['fold'];dest=R/f'chung_{k}_{name}_predictions.parquet'
        if dest.exists():return
        tr=d.loc[d.qi.between(*fold['train'])&d.label_end.lt(fold['validation_start'])]
        va=d.loc[d.qi.between(*fold['valid'])&d.label_end.lt(fold['test_date'])]
        te=d.loc[d.qi.eq(fold['test'])];meta={'fold':k,'model':name,'train':len(tr),'val':len(va),'test':len(te),'train_positive':int(tr.y.sum()),'val_positive':int(va.y.sum()),'test_positive':int(te.y.sum()),'test_date':fold['test_date']};start=time.time()
        if tr.y.nunique()<2 or va.y.nunique()<2:raise ValueError(('Single-class training/validation',meta))
        if name=='XGBoost225':p=np.mean([xgb(s).fit(tr[COLS],tr.y.astype(int)).predict_proba(te[COLS])[:,1] for s in SEEDS],axis=0)
        elif name=='LightGBM225':p=np.mean([lgb(s).fit(tr[COLS],tr.y.astype(int)).predict_proba(te[COLS])[:,1] for s in SEEDS],axis=0)
        else:
            cols=COLS if name.endswith('225') else P22;xt,xv,xs=scaler(tr,va,te,cols);m=cat(tr).fit(xt,tr.y.astype(int),eval_set=(xv,va.y.astype(int)),verbose=False);p=m.predict_proba(xs)[:,1];meta['best_iterations']=m.get_best_iteration()+1;meta['best_validation_auc']=m.get_best_score()['validation']['AUC']
        out=te[KEY+['y','label_end','rvol60']].assign(p1=p,fold=k);out.to_parquet(dest,index=False);meta['seconds']=time.time()-start;dump(H/f'chung_{k}_{name}_training.json',meta);print('Chung frozen',k,name,'iters',meta.get('best_iterations',300),'seconds',round(meta['seconds']),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(job,(f,n)) for f in folds for n in CHUNGMODELS]):future.result()
    print('All Chung predictions saved',flush=True)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','main_trees','kang_trees','main_lstm','kang_lstm','chung']);a=p.parse_args()
    if a.stage=='freeze':freeze();return
    check()
    if a.stage.endswith('_trees'):fit_tree_task(a.stage.split('_')[0])
    elif a.stage.endswith('_lstm'):fit_lstm_task(a.stage.split('_')[0])
    else:fit_chung()
if __name__=='__main__':main()
