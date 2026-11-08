"""Render the team charts from the included CSV/JSON only; no raw data or models needed."""
from pathlib import Path
import os,sys,csv,json,unicodedata
ROOT=Path(__file__).resolve().parents[2];TEAM=ROOT/'team';DATA=TEAM/'data'
# Optional local package location; ordinary users can install tools/requirements.txt.
for candidate in [ROOT/'.chart_deps',ROOT/'_archive/workspace/.chart_deps']:
    if candidate.is_dir():sys.path.insert(0,str(candidate));break
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'_archive/chart_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np

BG='#F3F6F9';INK='#162538';MUTED='#637387';BORDER='#DCE4EC';TEAL='#198E83';ORANGE='#D47B3F';GRAY='#8996A5';WHITE='#FFFFFF'
COLORS={'original66':GRAY,'legacy32':TEAL,'selected':ORANGE}
NAMES=json.loads((DATA/'reader_names.json').read_text(encoding='utf-8'))['model_names']

def font_setup():
    names=[]
    for p in [Path('C:/Windows/Fonts/msjh.ttc'),Path('C:/Windows/Fonts/msjhbd.ttc'),Path('C:/Windows/Fonts/NotoSansTC-VF.ttf')]:
        if p.exists():font_manager.fontManager.addfont(str(p));names.append(font_manager.FontProperties(fname=str(p)).get_name())
    if names:plt.rcParams['font.family']=[names[0],'DejaVu Sans']
    else:plt.rcParams['font.family']=['Noto Sans CJK TC','Noto Sans CJK JP','Arial Unicode MS','sans-serif']
    plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'path','font.size':11,'figure.facecolor':BG,'axes.facecolor':WHITE,'axes.edgecolor':BORDER,'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED})

def rows(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def find(table,**keys):return next(r for r in table if all(str(r[k])==str(v) for k,v in keys.items()))
def val(table,column,**keys):return float(find(table,**keys)[column])
def text(fig,x,y,s,size=12,color=INK,weight='normal',ha='left',va='top',**kw):return fig.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,**kw)
def panel(fig,x,y,w,h):
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=0.012',transform=fig.transFigure,facecolor=WHITE,edgecolor=BORDER,linewidth=.8,zorder=0))
def clean(ax):
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='both',length=0);ax.grid(axis='y',color='#E8EDF2',linewidth=.8,zorder=0);ax.set_axisbelow(True)
def finish(fig,stem):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
    # Catch canvas overflow, including source file references on each figure.
    bad=[]
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            b=t.get_window_extent(renderer)
            if b.x0< -3 or b.y0< -3 or b.x1>w+3 or b.y1>h+3:bad.append(t.get_text())
    if bad:raise ValueError('Text outside figure canvas: '+repr(bad))
    for suffix in ['png','svg']:fig.savefig(TEAM/f'{stem}.{suffix}',dpi=180,facecolor=BG)
    plt.close(fig)

def overview():
    table=rows('yearly_metrics.csv');means=rows('complete_year_averages.csv');allmeans=rows('three_period_averages.csv');intervals=rows('paired_intervals.csv')
    fig=plt.figure(figsize=(16,11.8),dpi=150)
    text(fig,.04,.965,'固定模型驗證｜精選32平均表現最佳',26,weight='bold')
    text(fig,.04,.918,'LightGBM固定參數・3種子平均機率・模型僅用2019–2023已成熟標籤訓練',12,MUTED)
    text(fig,.96,.962,'研究結果\n2026/10/31',10,MUTED,ha='right')
    for x in [.04,.355,.67]:panel(fig,x,.775,.29,.11)
    text(fig,.056,.865,'目前實測最佳特徵組',11,MUTED)
    text(fig,.056,.833,'32 欄',28,TEAL,'bold')
    text(fig,.17,.818,'保留基準26欄＋新增6欄',10.5,MUTED)
    text(fig,.371,.865,'三時段平均 AUROC｜2024–2026*',10.5,MUTED)
    text(fig,.371,.827,f"{val(allmeans,'mean_auroc',model='legacy32'):.4f}  vs  {val(allmeans,'mean_auroc',model='selected'):.4f}",23,weight='bold')
    text(fig,.371,.793,'開發期精選32              嚴格分期20',10,MUTED)
    text(fig,.686,.865,'結論',11,MUTED)
    text(fig,.686,.830,'精選32平均最佳',22,ORANGE,'bold')
    text(fig,.686,.793,'三組固定驗證比較；個別年度排名仍有差異。',10.5,MUTED)
    panel(fig,.04,.405,.565,.335);panel(fig,.635,.405,.325,.335)
    text(fig,.058,.725,'01 逐年排序能力｜AUROC',14,weight='bold')
    text(fig,.058,.694,'相同事件、相同模型設定；0.5近似隨機排序',10,MUTED)
    ax=fig.add_axes([.083,.463,.493,.205]);clean(ax)
    xs=np.arange(3)*1.4;bw=.29
    for i,name in enumerate(['original66','legacy32','selected']):
        ys=[val(table,'auroc',year=y,model=name) for y in [2024,2025,2026]]
        bars=ax.bar(xs+(i-1)*bw,ys,bw*.88,color=COLORS[name],label=NAMES[name],zorder=3)
        for bar,value in zip(bars,ys):ax.text(bar.get_x()+bar.get_width()/2,value+.003,f'{value:.4f}',ha='center',va='bottom',fontsize=10.5,color=COLORS[name],fontweight='bold')
    ax.axhline(.5,color='#A8B4C0',linestyle='--',linewidth=1)
    ax.set_ylim(.495,.625);ax.set_yticks([.50,.54,.58,.62]);ax.set_xticks(xs,['2024','2025','2026*']);ax.tick_params(labelsize=11)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.28),ncol=3,frameon=False,fontsize=10)
    text(fig,.653,.725,'02 完整年份平均｜2024–2025',14,weight='bold')
    cols=[.653,.758,.825,.892]
    for x,s in zip(cols,['方案','AUROC','AP','前20%']):text(fig,x,.681,s,10.5,MUTED)
    for yy,name in zip([.637,.591,.545],['original66','legacy32','selected']):
        r=find(means,model=name)
        for x,s in zip(cols,[NAMES[name],f"{float(r['mean_auroc']):.4f}",f"{float(r['mean_ap']):.4f}",f"{float(r['mean_top20']):.2%}"]):text(fig,x,yy,s,12,COLORS[name],weight='bold' if name=='legacy32' else 'normal')
    text(fig,.653,.482,'AP採average precision；前20%為反轉命中率。\n年度等權平均，並非交易報酬。',10.5,MUTED,linespacing=1.7)
    panel(fig,.04,.165,.565,.21);panel(fig,.635,.165,.325,.21)
    text(fig,.058,.359,'03 嚴格分期20 − 開發期精選32｜ΔAUROC',13.5,weight='bold')
    ax=fig.add_axes([.168,.216,.407,.108]);periods=['2024','2025','2026','2024--2025'];ys=np.arange(4)[::-1]
    for y,period in zip(ys,periods):
        r=find(intervals,period=period,reference='legacy32');point=float(r['delta_auroc']);lo=float(r['auroc_lo']);hi=float(r['auroc_hi'])
        ax.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',color=ORANGE,ecolor='#E4B38F',elinewidth=2,capsize=3,markersize=5,zorder=3)
    ax.axvline(0,color=MUTED,linestyle='--',lw=1);ax.set_yticks(ys,['2024','2025','2026*','2024–25平均']);ax.set_xlim(-.031,.017);ax.set_xticks([-.03,-.015,0,.015],['−0.030','−0.015','0','+0.015']);ax.tick_params(labelsize=9.4,length=0);ax.spines[['top','right','left','bottom']].set_visible(False);ax.set_ylim(-.6,3.6)
    text(fig,.058,.190,'區間均跨0；日期區塊重抽未校正特徵搜尋。',10,MUTED)
    text(fig,.653,.359,'04 特徵組定義',13.5,weight='bold')
    text(fig,.653,.322,'基準66：日週技術56＋融資券10。\n精選32：從90候選選出，保留基準26＋新6。\n嚴格20：只用2024前成熟標籤重新選出。\n完整中文、欄位與公式：見圖2及特徵文件。',10.8,linespacing=1.8)
    text(fig,.04,.137,'* 2026行情截至9/22，成熟事件至8/25；2024曾參與先前研究，並非三個全新完整測試年。',10,MUTED)
    text(fig,.04,.101,'詳細設定、全部指標與限制 → team/03_experiment_details.md',10.5,weight='bold')
    text(fig,.04,.073,'年度數值 → team/data/yearly_metrics.csv    區間 → team/data/paired_intervals.csv',10,MUTED)
    text(fig,.04,.047,'精選32全部欄位 → team/02_features_and_scope.png    每組公式 → team/04_feature_catalog.md',10,MUTED)
    finish(fig,'01_results_overview')

def feature_scope():
    sets=json.loads((DATA/'feature_sets.json').read_text(encoding='utf-8'));names=json.loads((DATA/'reader_names.json').read_text(encoding='utf-8'))['aliases'];catalog={r['feature']:r for r in rows('feature_catalog.csv')}
    selected=sets['legacy32']['features'];old=[n for n in selected if catalog[n]['original66']=='True'];new=[n for n in selected if n not in old]
    assert len(old)==26 and len(new)==6
    left=[n for n in old if catalog[n]['family']!='weekly'];right=[n for n in old if catalog[n]['family']=='weekly'];assert len(left)==len(right)==13
    fig=plt.figure(figsize=(16,11.8),dpi=150)
    text(fig,.04,.965,'開發期精選32｜完整特徵組成',25,weight='bold')
    text(fig,.04,.918,'組成：基準66保留26欄＋新增6欄；日／週技術21、融資券5、急漲路徑2、金額配置1、市場情境3。',11.8,MUTED)
    text(fig,.96,.962,'完整欄位版\n2026/10/31',10,MUTED,ha='right')
    for x in [.04,.355,.67]:panel(fig,x,.799,.29,.083)
    for x,head,sub in [(.04,'基準保留26欄','日／週技術21＋融資券5'),(.355,'新增事件／市場6欄','急漲路徑2＋金額配置1＋市場情境3'),(.67,'目前固定驗證平均最佳','三時段平均AUROC 0.5693（三組比較）')]:
        text(fig,x+.016,.869,head,16,TEAL if x<.6 else ORANGE,'bold');text(fig,x+.016,.823,sub,10.1,MUTED)
    panel(fig,.04,.391,.44,.368);panel(fig,.52,.391,.44,.368)
    text(fig,.058,.744,'01 日線／金額6＋背離2＋融資券5',13.8,weight='bold')
    text(fig,.538,.744,'02 週線技術13',13.8,weight='bold')
    for ns,xname,xcode in [(left,.058,.271),(right,.538,.748)]:
        for yy,n in zip(np.linspace(.694,.421,13),ns):
            text(fig,xname,yy,names[n],10.8);text(fig,xcode,yy,n,10.3,TEAL)
    panel(fig,.04,.191,.92,.166)
    text(fig,.058,.343,'03 新增6欄｜急漲路徑、金額配置與市場情境',13.8,weight='bold')
    pairs=[new[:3],new[3:]];assert all(len(g)==3 for g in pairs)
    for ns,xname,xcode in [(pairs[0],.058,.292),(pairs[1],.538,.752)]:
        for yy,n in zip([.298,.263,.228],ns):
            text(fig,xname,yy,names[n],10.5);text(fig,xcode,yy,n,10.1,ORANGE)
    text(fig,.04,.166,'組成：日／週技術21＋融資券5＋研究新增6；完整欄位順序與公式另存CSV及JSON。',10.3,MUTED)
    text(fig,.04,.136,'選擇依2021–2023開發平均，部分2023標籤跨2024；最終模型僅以2024前成熟事件訓練。',10,MUTED)
    text(fig,.04,.101,'每欄中文、精確公式、其他組完整名單 → team/04_feature_catalog.md',10.5,weight='bold')
    text(fig,.04,.073,'特徵選擇、消融與跨年結果 → team/05_research_story.md',10,MUTED)
    text(fig,.04,.047,'機器可用欄位順序 → team/data/feature_sets.json    全部90候選公式 → team/data/feature_catalog.csv',10,MUTED)
    finish(fig,'02_features_and_scope')


def research_journey():
    history=json.loads((DATA/'research_journey.json').read_text(encoding='utf-8'))
    fig=plt.figure(figsize=(16,13.3),dpi=150)
    text(fig,.04,.965,'特徵研究結論總覽',26,weight='bold')
    text(fig,.04,.921,'研究任務：急漲5期至少15%後，於第一個下跌日盤後估計未來20筆報價的反轉風險。',11.8,MUTED)
    text(fig,.04,.892,'評估範圍：一般特徵、急漲路徑、量價配置、消融、跨年轉移與固定模型期外驗證。',11.8,MUTED)
    text(fig,.96,.962,'結論摘要\n2026/10/31',10,MUTED,ha='right')
    for i,stage in enumerate(history['stages']):
        x=.04 if i%2==0 else .52;y=[.654,.434,.214][i//2];panel(fig,x,y,.44,.184)
        text(fig,x+.016,y+.169,f"{i+1:02d}  {stage['title']}",15,TEAL if i<4 else ORANGE,'bold')
        text(fig,x+.016,y+.136,stage['cohort'],9.8,MUTED)
        content='設定：'+stage['method']+'\n結果：'+stage['result']+'\n判定：'+stage['finding']
        wrapped=[]
        for paragraph in content.split('\n'):
            line='';width=0
            for ch in paragraph:
                amount=2 if unicodedata.east_asian_width(ch) in 'WF' else 1
                if width+amount>82:wrapped.append(line);line='';width=0
                line+=ch;width+=amount
            wrapped.append(line)
        text(fig,x+.016,y+.106,'\n'.join(wrapped),11.2,linespacing=1.5)
    text(fig,.04,.188,'比較規則：早期13,700事件與後來15,040／14,801事件口徑不同；不能把跨階段分數相減當成增益。',10.1,MUTED)
    text(fig,.04,.146,'目前實測最佳：開發期精選32；以三組固定驗證的三時段平均AUROC評比。',14,weight='bold')
    text(fig,.04,.114,'資料界線：2024曾用於探索；2026行情截至9/22，可成熟評分的最後事件為8/25。',10.2,MUTED)
    text(fig,.04,.092,'尚待完成：Kang & Kim的XGBoost／LSTM、Chung的CatBoost完整論文復現。',9.8,MUTED)
    text(fig,.04,.065,'研究結果、設定與限制 → team/05_research_story.md    74筆數值證據 → team/data/research_evidence.csv',10.2,weight='bold')
    text(fig,.04,.039,'精選32每一欄 → team/02_features_and_scope.png    所有公式 → team/04_feature_catalog.md',10.2,MUTED)
    finish(fig,'00_research_journey')


if __name__=='__main__':
    font_setup();research_journey();feature_scope();overview();print('Rendered3 self-contained research figures, including all32 named columns, in PNG andSVG.')
