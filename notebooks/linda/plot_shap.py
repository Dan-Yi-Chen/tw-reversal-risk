from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=Path('data/shap_frozen') if Path('data/shap_frozen/importance.csv').exists() else Path('/mnt/data')
OUT=ROOT/'charts';OUT.mkdir(exist_ok=True)
imp=pd.read_csv(DATA/'importance.csv').sort_values('rank')
group=pd.read_csv(DATA/'group_importance.csv')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

# Candidate Chinese fonts on macOS
font_paths = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

font_found = False

for path in font_paths:
    if Path(path).exists():
        font_manager.fontManager.addfont(path)

        font_name = font_manager.FontProperties(
            fname=path
        ).get_name()

        plt.rcParams["font.family"] = font_name

        print(f"Using font: {font_name}")
        font_found = True
        break

if not font_found:
    print("No Chinese font found. Using default font.")

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams['axes.unicode_minus']=False

def save(name):
    plt.tight_layout();plt.savefig(OUT/name,dpi=200,bbox_inches='tight');plt.close()

# 1 Top 15
s=imp.head(15).iloc[::-1]
plt.figure(figsize=(10,7));plt.barh(s.feature,s.mean_abs_shap)
plt.xlabel('Mean absolute SHAP (log-odds)');plt.title('Frozen LightGBM — Top 15 Features')
save('01_top15_importance.png')

# 2 Group importance
s=group.sort_values('mean_abs_shap')
plt.figure(figsize=(9,4.8));plt.barh(s.group,s.mean_abs_shap)
plt.xlabel('Mean absolute summed group SHAP');plt.title('Feature Group Net Contribution')
save('02_group_importance.png')

# 3 Year heatmap top 15
s=imp.head(15); arr=s[['mean_abs_2021','mean_abs_2022','mean_abs_2023']].to_numpy()
fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(arr,aspect='auto',cmap='Blues')
ax.set_yticks(range(len(s)),s.feature);ax.set_xticks(range(3),['2021','2022','2023']);ax.set_title('Yearly Mean Absolute SHAP — Top 15')
fig.colorbar(im,ax=ax,label='Mean |SHAP|');save('03_yearly_importance_heatmap.png')

# 4 ranks for top 15 overall
s=imp.head(15);fig,ax=plt.subplots(figsize=(9,7))
for _,r in s.iterrows():
    ax.plot([2021,2022,2023],[r.rank_2021,r.rank_2022,r.rank_2023],marker='o',alpha=.75,label=r.feature)
ax.invert_yaxis();ax.set_xticks([2021,2022,2023]);ax.set_ylabel('Importance rank (lower is better)');ax.set_title('Yearly Rank Changes — Overall Top 15');ax.legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=8)
save('04_yearly_rank_changes.png')

# 5 beeswarm-style scatter, full parquet when possible
try:
    df=pd.read_parquet(DATA/'shap_dev.parquet')
except Exception:
    df=pd.read_csv(DATA/'shap_dev.csv')
features=imp.head(15).feature.tolist()
fig,ax=plt.subplots(figsize=(10,8));rng=np.random.default_rng(42)
for i,f in enumerate(features):
    x=df['shap_'+f].to_numpy(dtype=float);v=df[f].to_numpy(dtype=float)
    finite=np.isfinite(x)&np.isfinite(v);x=x[finite];v=v[finite]
    if len(x)>3000:
        idx=rng.choice(len(x),3000,replace=False);x=x[idx];v=v[idx]
    if len(x)==0:continue
    lo,hi=np.nanpercentile(v,[5,95]);norm=np.clip((v-lo)/(hi-lo),0,1) if hi>lo else np.full(len(v),.5)
    ax.scatter(x,np.full(len(x),i)+rng.normal(0,.12,len(x)),c=norm,cmap='coolwarm',vmin=0,vmax=1,s=5,alpha=.4,rasterized=True)
ax.axvline(0,color='gray',lw=.8);ax.set_yticks(range(len(features)),features);ax.invert_yaxis();ax.set_xlabel('SHAP value (log-odds)');ax.set_title('SHAP Distribution — Top 15 (blue=low, red=high feature value)')
save('05_shap_beeswarm.png')

# 6 dependence top 3
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
for ax,f in zip(axes,features[:3]):
    x=df[f].to_numpy(dtype=float);y=df['shap_'+f].to_numpy(dtype=float);valid=np.isfinite(x)&np.isfinite(y)
    ax.scatter(x[valid],y[valid],s=6,alpha=.25);ax.axhline(0,color='gray',lw=.8)
    ax.set_xlabel(f);ax.set_ylabel('SHAP value');ax.set_title(f)
fig.suptitle('SHAP Dependence — Top 3 Features');save('06_shap_dependence_top3.png')
print('Saved charts to:',OUT)
print('SHAP rows used:',len(df))
