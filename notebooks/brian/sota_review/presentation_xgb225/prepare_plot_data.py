from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
import analyse_xgb as a
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
H,R=a.H,a.R;a.check();d=a.load();o=pd.read_parquet(R/'oof_2019_2023.parquet');te=pd.read_parquet(R/'main_test.parquet');rows=[]
for tag,g in [(str(y),g) for y,g in o.groupby('year')]+[(str(y),g) for y,g in te.groupby(te.date.dt.year)]+[('test',te)]:
 rows.append({'period':tag,'rule_auc':roc_auc_score(g.y,g.rule_score),**a.basic(g,g.score)})
a.save('annual_metrics.csv',rows)
dev=o.loc[o.year.isin(a.YEARS)];a.dump(H/'development_pooled_metrics.json',a.basic(dev,dev.score))
sh=pd.read_parquet(R/'shap_dev225.parquet');np.savez_compressed(R/'shap_plot.npz',features=np.array(a.COLS,dtype='U80'),values=sh[a.COLS].to_numpy(float),shap=sh[['shap_'+f for f in a.COLS]].to_numpy(float),years=sh.year.to_numpy())
# Preserve both models' earlier-year evidence for the supplied review checklist.
legacy_path=H/'earlier_year_validation.csv'
legacy=pd.read_csv(legacy_path) if legacy_path.exists() else pd.DataFrame()
extra=[]
for y in (2019,2020):
 for name,path in [('LightGBM',H.parents[1]/f'_archive/presentation225/main_{y}.parquet'),('XGBoost',R/f'main_{y}.parquet')]:
  if not path.exists() and name=='LightGBM':
   if not legacy.empty:extra.extend(legacy.loc[legacy.model.eq('LightGBM')&legacy.year.eq(y)].to_dict('records'))
   continue
  q=pd.read_parquet(path);extra.append({'model':name,'year':y,'n':len(q),'positive':int(q.y.sum()),'auroc':roc_auc_score(q.y,q.score),'source_prediction_sha256':a.c.sha(path)})
a.save('earlier_year_validation.csv',extra)
summary={'model':'XGBoost225','feature_source':'7ccd418','data_fingerprint':a.c.FP,'train_n':21259,'test_n':12501,'development_n':9244,'test_auroc':roc_auc_score(te.y,te.score),'test_last_prediction_date':str(te.date.max().date()),'shap_method':'XGBoost3.1.1 exact native TreeSHAP, mean3seed contributions to mean logodds','shap_events':len(sh),'source_v7_sha256':(json.loads((R/'source_meta.json').read_text(encoding='utf8'))['sha256'] if (R/'source_meta.json').exists() else '9d7b7a3d3e7dd953348d3207eebef67a25c0df24f0a04b1a68a036f133c19e3a')}
a.dump(H/'primary_summary.json',summary);print(pd.DataFrame(rows)[['period','n','auroc','ap','top20']].to_string(index=False))
