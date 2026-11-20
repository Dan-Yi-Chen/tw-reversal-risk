from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyse_xgb as a
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
H,R=a.H,a.R
a.check()
cal=pd.DatetimeIndex(a.c.load_market('TAIEX',end=a.c.END).date).sort_values()
oof=pd.read_parquet(R/'oof_2019_2023.parquet')
rows=[]
for year,g in oof.groupby('year'):
 y=g.y.to_numpy(int);s=g.score.to_numpy();rule=g.rule_score.to_numpy()
 bs=[]
 for ix in a.c.draws(g,cal,20):
  b=roc_auc_score(y[ix],s[ix]);r=roc_auc_score(y[ix],rule[ix]);bs.append([b,r,b-r])
 lo,hi=np.quantile(bs,[.025,.975],axis=0)
 point=[roc_auc_score(y,s),roc_auc_score(y,rule),roc_auc_score(y,s)-roc_auc_score(y,rule)]
 for j,metric in enumerate(['main_auc','rule_auc','main_minus_rule']):
  rows.append({'analysis':'development','period':str(year),'metric':metric,'estimate':point[j],'lo':lo[j],'hi':hi[j]})
 print('Development intervals',year,flush=True)
a.save('development_intervals.csv',rows)
# Equal-year differences for the ablation families, all using the same year-specific resamples.
arms=['base66','breadth75','breadth93','stock198','no_margin195','international234']
frames={};bs={arm:[] for arm in arms};annual=[]
for year in a.YEARS:
 g=oof.loc[oof.year.eq(year)].copy()
 for arm in arms:
  p=pd.read_parquet(R/f'ablation_{arm}_{year}.parquet')
  g=g.merge(p[a.KEY+['score']].rename(columns={'score':arm}),on=a.KEY,validate='one_to_one')
 frames[year]=g
rng=np.random.default_rng(20261120)
byyear={year:iter(a.c.draws(g,cal,20)) for year,g in frames.items()}
per={arm:{year:[] for year in a.YEARS} for arm in arms}
for n in range(1000):
 for year,g in frames.items():
  ix=next(byyear[year]);y=g.y.to_numpy(int)[ix];main=roc_auc_score(y,g.score.to_numpy()[ix])
  for arm in arms:
   per[arm][year].append(roc_auc_score(y,g[arm].to_numpy()[ix])-main)
 if (n+1)%250==0:print('Ablation intervals',n+1,flush=True)
for arm in arms:
 pts=[]
 for year,g in frames.items():
  estimate=roc_auc_score(g.y,g[arm])-roc_auc_score(g.y,g.score);pts.append(estimate)
  lo,hi=np.quantile(per[arm][year],[.025,.975])
  annual.append({'arm':arm,'period':str(year),'contrast':'arm_minus_main225','estimate':estimate,'lo':lo,'hi':hi})
 v=np.mean([per[arm][year] for year in a.YEARS],axis=0)
 lo,hi=np.quantile(v,[.025,.975])
 annual.append({'arm':arm,'period':'mean2021-2023','contrast':'arm_minus_main225','estimate':np.mean(pts),'lo':lo,'hi':hi})
a.save('ablation_intervals.csv',annual)
print('Ablation uncertainty saved',flush=True)
