from pathlib import Path
import sys,os
B=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;R=Path(os.environ.get('XGB225_RUN_DIR',str(B/'_archive/presentation_xgb225')));O=H/'figures';O.mkdir(exist_ok=True)
sys.path.insert(0,str(B/'_archive/workspace/.chart_deps'));os.environ['MPLCONFIGDIR']=str(R/'mpl-cache')
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LinearSegmentedColormap
CM=LinearSegmentedColormap.from_list('team3',['#ECF2F6','#2A9D8F','#0F1B2D'])
T='#2A9D8F';N='#0F1B2D';E='#E4572E';G='#8796A5';P='#ECF2F6';M='#147F75'
plt.rcParams.update({'font.family':'Calibri','font.size':11,'axes.labelcolor':N,'text.color':N,'axes.edgecolor':'#CCD5DC','xtick.color':'#5B6B7B','ytick.color':'#5B6B7B','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'figure.facecolor':'white','savefig.facecolor':'white'})
def read(n):return pd.read_csv(H/(n+'.csv'))
def save(fig,n):fig.savefig(O/(n+'.png'),dpi=220,bbox_inches=None);plt.close(fig)
def standard(title):
 f,a=plt.subplots(figsize=(7.3,4.106));f.subplots_adjust(left=.12,right=.97,bottom=.17,top=.87);a.set_title(title,pad=12);a.grid(axis='y',alpha=.3,zorder=0);return f,a
lab=read('label_sensitivity')
f,axs=plt.subplots(1,3,figsize=(6.9,3.88),sharey=True);f.subplots_adjust(left=.10,right=.96,bottom=.22,top=.76,wspace=.18)
for a,(rise,d) in zip(axs,lab.groupby('rise')):
 mat=d.pivot(index='horizon',columns='barrier',values='mean_auroc');im=a.imshow(mat,vmin=float(lab.mean_auroc.min()),vmax=float(lab.mean_auroc.max()),cmap=CM,aspect='auto');a.set_title(f'Surge {rise:.0%}',fontsize=12);a.set_xticks(range(3),[f'±{x:.0%}' for x in mat.columns]);a.set_yticks(range(3),[f'{x} days' for x in mat.index]);a.set_xlabel('Barrier')
 for i in range(3):
  for j in range(3):a.text(j,i,f'{mat.iloc[i,j]:.3f}',ha='center',va='center',fontsize=11,color='white' if mat.iloc[i,j]>.577 else N)
 if rise==.15:
  from matplotlib.patches import Rectangle
  a.add_patch(Rectangle((.5,.5),1,1,fill=False,edgecolor=E,lw=2.5))
f.suptitle('225-input XGBoost: mean validation AUROC (2021–2023)',fontsize=13,fontweight='bold');f.text(.5,.05,'Different labels define different tasks. Orange box = unchanged main label.',ha='center',fontsize=10,color='#5B6B7B');save(f,'label_grid')
ab=read('ablation_metrics');models=read('model_metrics');ints=read('comparison_intervals');dev=read('development_intervals');ai=read('ablation_intervals')
arms=['base66','breadth75','breadth93','stock198','no_margin195','main225'];names=['Levels only (66)','+ Market levels (75)','+ Market dynamics (93)','+ Stock dynamics (198)','No margin family (195)','Full main set (225)']
f,a=standard('Feature families under the same XGBoost settings');y=np.arange(len(arms));dv=[ab[(ab.arm==s)&(ab.period!='test')].auroc.mean() for s in arms];tv=[ab[(ab.arm==s)&(ab.period=='test')].auroc.iloc[0] for s in arms];a.cla();a.scatter(dv,y-.10,color=T,s=50,label='Dev. equal-year mean',zorder=3);a.scatter(tv,y+.10,color=N,marker='D',s=45,label='Test pooled',zorder=3);a.set_yticks(y,names,fontsize=10);a.invert_yaxis();a.set_xlim(.55,.60);a.set_xlabel('AUROC');a.grid(axis='x',alpha=.3);a.legend(loc='lower right',fontsize=9);a.set_title('Feature families under the same XGBoost settings',pad=12);f.subplots_adjust(left=.32);save(f,'feature_sets')
# Overall annual validation and test plot, main-model intervals
f,a=standard('225-input XGBoost and first-decline rule');yrs=['2021','2022','2023','2024','2025','2026','Pooled\ntest'];yy=[];rr=[];lo=[];hi=[]
for s in yrs[:3]:
 d=dev[(dev.period.astype(str)==s)&(dev.metric=='main_auc')].iloc[0];yy.append(d.estimate);lo.append(d.lo);hi.append(d.hi);rr.append(dev[(dev.period.astype(str)==s)&(dev.metric=='rule_auc')].estimate.iloc[0])
for s in ['2024','2025','2026']:
 vals=read('annual_metrics').set_index('period').auroc.to_dict();yy.append(vals[s]);q=ints[(ints.analysis=='main_vs_rule')&(ints.period.astype(str)==s)].iloc[0];rr.append(vals[s]-q.estimate);lo.append(np.nan);hi.append(np.nan)
q=ints[(ints.analysis=='model_auc')&(ints.period=='XGBoost')].iloc[0];yy.append(q.estimate);lo.append(q.lo);hi.append(q.hi);rr.append(float(read('annual_metrics').set_index('period').loc['test','rule_auc']))
x=np.arange(7);a.axvspan(2.5,6.5,color=P,zorder=0);a.plot(x,rr,'s--',color=G,label='First-decline rule',ms=5);a.plot(x,yy,'o-',color=T,label='XGBoost 225',ms=6);mask=np.isfinite(lo);a.errorbar(x[mask],np.array(yy)[mask],yerr=[np.array(yy)[mask]-np.array(lo)[mask],np.array(hi)[mask]-np.array(yy)[mask]],fmt='none',color=T,capsize=3)
for xx,v in zip(x,yy):a.text(xx,v+.006,f'{v:.3f}',ha='center',fontsize=10)
a.axhline(.5,color=G,lw=.8);a.set_xticks(x,yrs);a.set_ylim(.48,.65);a.set_ylabel('AUROC');a.legend(loc='upper left',fontsize=10);f.text(.52,.025,'Shading = 2024–2026 test. Bars shown for development and pooled test: 95% 20-session block CI.',ha='center',fontsize=9,color='#5B6B7B');save(f,'overall_auc')
f,a=standard('Test events ranked by the 225-input score');annual=read('annual_metrics').set_index('period').loc[['2024','2025','2026','test']];allrate=annual.reversal_rate.to_numpy();top=annual.top20.to_numpy();x=np.arange(4);a.bar(x-.17,allrate,.33,color=G,label='All events',zorder=2);a.bar(x+.17,top,.33,color=T,label='Highest-scoring 20%',zorder=2)
for xx,v in zip(x-.17,allrate):a.text(xx,v+.009,f'{v:.1%}',ha='center')
for xx,v in zip(x+.17,top):a.text(xx,v+.009,f'{v:.1%}',ha='center')
a.set_xticks(x,['2024','2025','2026 to Oct 15','Pooled test']);a.set_ylim(0,.85);a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));a.set_ylabel('Observed reversal rate');a.legend(loc='upper center',bbox_to_anchor=(.5,1.02),ncol=2,fontsize=9);save(f,'top20')
d=read('deciles');d=d[(d.period=='pooled')&d.group.isin([str(i) for i in range(1,11)])].copy();d['g']=d.group.astype(int);d=d.sort_values('g');f,a=standard('Risk groups from earlier-year score cutoffs');a.plot(d.g,d.reversal_rate,'o-',color=T,lw=2,label='Reversal rate');a.axhline(float(read('deciles').query("period=='pooled' and group=='all'").reversal_rate.iloc[0]),color=G,ls='--',lw=1,label='All-event reversal rate');a.set_xticks(range(1,11));a.set_xlabel('Earlier-OOF decile cutoff group (1 = lowest risk)');a.set_ylim(.30,.8);a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));a.set_ylabel('Observed reversal rate');b=a.twinx();b.bar(d.g,d.return_mean,width=.55,color=E,alpha=.28,label='20-session average return');b.axhline(0,color=E,alpha=.4,lw=.7);b.set_ylim(-.08,.12);b.set_ylabel('Average return, no costs',color=E);b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));a.set_zorder(b.get_zorder()+1);a.patch.set_visible(False);a.legend(loc='upper left',fontsize=9);b.legend(loc='upper right',fontsize=9);f.subplots_adjust(right=.85);save(f,'deciles')
f,a=standard('Common 225 inputs: model comparison on test');ks=['XGBoost','LightGBM','CatBoost','隨機森林','邏輯迴歸'];namesm=['XGBoost','LightGBM','CatBoost','Random Forest','Logistic Regression']
for i,k in enumerate(ks):
 q=ints[(ints.analysis=='model_auc')&(ints.period==k)].iloc[0];a.errorbar(q.estimate,i,xerr=[[q.estimate-q.lo],[q.hi-q.estimate]],fmt='o',color=T if i==0 else N,capsize=4,ms=7);a.text(q.hi+.002,i,f'{q.estimate:.3f}',va='center',fontsize=11)
a.set_yticks(range(5),namesm);a.invert_yaxis();a.set_xlim(.52,.64);a.set_xlabel('Test AUROC, 95% 20-session block CI');a.grid(axis='x',alpha=.3);a.grid(axis='y',visible=False);f.subplots_adjust(left=.27);save(f,'models')
f,a=standard('Reduced input set minus full 225');sel=ai[(ai.period=='mean2021-2023')&(ai.arm!='international234')];xv=sel.estimate.to_numpy();yl=np.arange(len(sel));a.errorbar(xv,yl,xerr=[xv-sel.lo.to_numpy(),sel.hi.to_numpy()-xv],fmt='o',color=T,capsize=4);a.axvline(0,color=G,ls='--');labels=dict(zip(arms,names));a.set_yticks(yl,[labels[s] for s in sel.arm],fontsize=10);a.invert_yaxis();a.set_xlabel('Mean dev. AUROC difference, paired 95% block CI');a.grid(axis='x',alpha=.3);a.grid(axis='y',visible=False);f.subplots_adjust(left=.32);save(f,'ablation')
s=read('seed_metrics');f,a=standard('Sensitivity to the three fixed random seeds');periods=['2019','2020','2021','2022','2023','test']
for seed,col,m in [(0,T,'o'),(1,N,'s'),(2,E,'^')]:
 ss=s[s.seed==seed].set_index('period');a.plot(range(6),[ss.loc[p,'auroc'] for p in periods],marker=m,color=col,label=f'Seed {seed}',lw=1)
a.set_xticks(range(6),['2019','2020','2021','2022','2023','Test pooled']);a.set_ylabel('AUROC');a.set_ylim(.50,.69);a.legend(ncol=3,fontsize=10);save(f,'robustness')
sh=read('shap_importance');npz=np.load(R/'shap_plot.npz',allow_pickle=False);features=npz['features'].tolist();vals=npz['values'];sv=npz['shap'];years=npz['years'];friendly={'mkt_taiex_gap20_d5':'TAIEX MA20 gap change','w_high_gap_52':'52-week high gap','mkt_nh_nl60':'Net 60-day highs/lows','mkt_adl_chg20_d5':'ADL20 change (d5)','mkt_adr10_a5':'ADR10 acceleration','atr_14_d5':'ATR14 change','kd_d':'KD D','ma_gap_5':'MA5 gap','mkt_taiex_gap20':'TAIEX MA20 gap','mkt_adl_chg20':'ADL20 change','mkt_nh_nl60_a5':'Net highs/lows accel.','w_gap_1_a5':'Weekly gap accel.','mkt_adl_chg20_a5':'ADL20 acceleration','mkt_adl_gap20_d5':'ADL gap change','mkt_above_ma20':'Above MA20 share'}
# Beeswarm: deterministic jitter shows all 9244 events for each of 15 top features
f,a=plt.subplots(figsize=(5.0,4.0));f.subplots_adjust(left=.37,right=.96,bottom=.14,top=.90);rng=np.random.default_rng(0)
for i,k in enumerate(sh.feature.head(15)):
 j=features.index(k);v=vals[:,j];p=np.nanpercentile(v,[5,95]);c=np.clip((v-p[0])/(p[1]-p[0]+1e-15),0,1);a.scatter(sv[:,j],14-i+rng.uniform(-.29,.29,len(v)),c=c,cmap='coolwarm',s=2,alpha=.35,rasterized=True,edgecolors='none')
a.axvline(0,color=G,lw=.8);a.set_yticks(range(15),[friendly.get(k,k) for k in sh.feature.head(15)][::-1],fontsize=8);a.set_xlabel('SHAP value (log-odds)',fontsize=9);a.set_title('225-input SHAP: top 15 (blue = low, red = high)',fontsize=10);a.tick_params(axis='x',labelsize=8);save(f,'beeswarm')
f,axs=plt.subplots(1,3,figsize=(10.2,3.05));f.subplots_adjust(left=.06,right=.98,bottom=.20,top=.80,wspace=.33)
for a,k in zip(axs,sh.feature.head(3)):
 j=features.index(k);a.scatter(vals[:,j],sv[:,j],s=2,alpha=.20,color='#3B91BB',rasterized=True);a.axhline(0,color=G,lw=.7);a.set_xlabel(k,fontsize=9);a.set_ylabel('SHAP (log-odds)',fontsize=9);a.set_title(friendly.get(k,k),fontsize=10);a.tick_params(labelsize=9)
f.suptitle('225-input XGBoost: three largest mean absolute SHAP values',fontsize=12);save(f,'dependence')
f,a=plt.subplots(figsize=(4.0,3.55));f.subplots_adjust(left=.48,right=.91,bottom=.13,top=.88);top=sh.head(10);mat=top[['rank_2021','rank_2022','rank_2023']].to_numpy();a.imshow(mat,cmap='YlGnBu_r',vmin=1,vmax=20,aspect='auto');a.set_xticks(range(3),['2021','2022','2023']);a.set_yticks(range(10),[friendly.get(k,k) for k in top.feature],fontsize=8)
for i in range(10):
 for j in range(3):a.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]<9 else N,fontsize=10)
a.set_title('Annual rank of pooled top 10',fontsize=11);save(f,'rank_stability')
f,a=plt.subplots(figsize=(4.55,3.55));f.subplots_adjust(left=.15,right=.95,bottom=.15,top=.88)
for k,cc in zip(sh.feature.head(5),[T,N,E,G,M]):
 rr=sh[sh.feature==k].iloc[0];a.plot([2021,2022,2023],[rr['rank_2021'],rr['rank_2022'],rr['rank_2023']],marker='o',label=friendly.get(k,k),lw=1.5,color=cc)
a.invert_yaxis();a.set_xticks([2021,2022,2023]);a.set_ylabel('Importance rank');a.set_title('Pooled top-five signals across years',fontsize=11);a.legend(loc='lower left',fontsize=8);a.grid(alpha=.25);save(f,'rank_lines')
f,a=standard('Nine extra market inputs added to the 225 main inputs');sel=ai[(ai.arm=='international234')];lab2=['2021','2022','2023','Equal-year mean'];sel=sel.set_index('period').loc[['2021','2022','2023','mean2021-2023']];x=np.arange(4);a.errorbar(x,sel.estimate,yerr=[sel.estimate-sel.lo,sel.hi-sel.estimate],fmt='o',color=T,capsize=4,ms=7);a.axhline(0,color=G,ls='--');a.set_xticks(x,['2021','2022','2023','Equal-year\nmean']);a.set_ylabel('AUROC difference: 234 minus 225');a.set_ylim(min(-.02,float(sel.lo.min())-.008),max(.025,float(sel.hi.max())+.008));f.subplots_adjust(bottom=.23);save(f,'international')
(H/'plot_manifest.json').write_text(__import__('json').dumps({'figures':sorted(p.name for p in O.glob('*.png')),'n_shap_events':len(vals),'top3':sh.feature.head(3).tolist()},indent=2),encoding='utf8')
print('Saved',len(list(O.glob('*.png'))),'figures', 'label range',lab.mean_auroc.min(),lab.mean_auroc.max(), 'reversal share',lab.reversal_rate.min(),lab.reversal_rate.max())
