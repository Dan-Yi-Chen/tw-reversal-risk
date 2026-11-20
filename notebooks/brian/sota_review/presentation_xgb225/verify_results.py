"""Independent report checks; optional local predictions are ignored by Git."""
from pathlib import Path
import argparse,json,csv,math,statistics,hashlib
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--predictions',action='store_true');args=p.parse_args()
def read(n,sub=''):return list(csv.DictReader((P/sub/(n+'.csv')).open(encoding='utf8')))
def get(a,**kw):return next(r for r in a if all(str(r[k])==str(v) for k,v in kw.items()))
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10),(a,b)
m=read('model_metrics');a=read('annual_metrics');x=get(m,model='XGBoost',period='test');close(x['auroc'],get(a,period='test')['auroc']);assert int(x['n'])==12501 and int(x['top20_n'])==2501;close(float(x['top20_reversals'])/float(x['top20_n']),x['top20'])
for r in m:close(2*float(r['precision'])*float(r['recall'])/(float(r['precision'])+float(r['recall'])),r['f1'])
label=read('label_sensitivity');r=next(r for r in label if float(r['rise'])==.15 and int(r['horizon'])==20 and float(r['barrier'])==.10);close(r['mean_auroc'],statistics.mean(float(r['auroc']) for r in m if r['model']=='XGBoost' and r['period']!='test'))
imp=read('shap_importance');assert [r['feature'] for r in imp[:3]]==['mkt_taiex_gap20_d5','w_high_gap_52','mkt_nh_nl60'];assert sum(int(r['features']) for r in read('shap_groups'))==225
ch=read('chung_summary','paper_comparison');r=get(ch,scope='all10folds',model='XGBoost225');assert int(r['total_events'])==18018 and int(r['total_positive'])==688
checks={'csv_primary_model_metrics':True,'f1_recomputed':True,'label_grid_main_matches':True,'shap225_and_top3':True,'paper_cohorts':True}
if args.predictions:
 import sys,os
 for v in os.environ.get('TWRISK_DEP_PATHS','').split(os.pathsep):
  if v:sys.path.insert(0,v)
 import pandas as pd,numpy as np
 from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score
 R=Path(os.environ.get('XGB225_RUN_DIR',P.parents[1]/'_archive/presentation_xgb225'))
 q=pd.read_parquet(R/'main_test.parquet');assert len(q)==12501 and q[['code','date']].duplicated().sum()==0
 close(roc_auc_score(q.y,q.score),x['auroc']);close(average_precision_score(q.y,q.score),x['ap']);close(accuracy_score(q.y,q.score>=.5),x['accuracy']);assert q.date.max()==pd.Timestamp('2026-10-15')
 raw=q.score.to_numpy();idx=np.argsort(-raw,kind='stable')[:math.ceil(.2*len(q))];assert int(q.y.iloc[idx].sum())==1572
 pc=R/'paper_comparison';sys.path.insert(0,str(P/'paper_comparison'));import fit as f;f.check()
 qm=pd.read_parquet(pc/'main_XGBoost225_predictions.parquet');print('Paper prediction columns',list(qm.columns))
 from sklearn.metrics import f1_score
 for r in read('main_metrics','paper_comparison'):
  if r['period']!='pooled':continue
  v=pd.read_parquet(pc/('main_'+r['model']+'_predictions.parquet'));close(roc_auc_score(v.y,v.p1),r['auroc']);close(average_precision_score(v.y,v.p1),r['ap']);close(f1_score(v.y,v.p1>=.5),r['f1'])
 for r in read('kang_metrics','paper_comparison'):
  if r['period']!='pooled':continue
  v=pd.read_parquet(pc/('kang_'+r['model']+'_predictions.parquet'));pr=v[['p0','p1','p2']].to_numpy(dtype=float);au=[roc_auc_score(v.y==k,pr[:,k]) for k in range(3)]
  close(np.dot(np.bincount(v.y.astype(int),minlength=3)/len(v),au),r['weighted_auc']);close(f1_score(v.y,pr.argmax(1),average='macro'),r['macro_f1'])
  hit=v.y!=2;close(roc_auc_score(v.loc[hit,'y']==1,pr[hit,1]/(pr[hit,0]+pr[hit,1])),r['direction_auc'])
 for r in read('chung_summary','paper_comparison'):
  if r['scope']!='all10folds' or r['model']=='rvol60_rule':continue
  au=[];ap=[]
  for fold in range(10):
   v=pd.read_parquet(pc/f'chung_{fold}_{r["model"]}_predictions.parquet');au.append(roc_auc_score(v.y,v.p1));ap.append(average_precision_score(v.y,v.p1))
  close(np.mean(au),r['auroc']);close(np.mean(ap),r['ap']);close(np.std(au),r['auc_std'])
 checks['paper_model_metrics_independently_recomputed']=True
 # All paper input and fitting-code SHA256 values are checked by the frozen protocol.
 checks.update(main_predictions_independently_recomputed=True,paper_frozen_inputs_and_sources=True)
 print(json.dumps(checks));(R/'independent_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
else:print(json.dumps(checks))

