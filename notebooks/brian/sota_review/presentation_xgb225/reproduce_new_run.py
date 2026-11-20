"""Create a new, isolated reproduction without overwriting the frozen evidence."""
from pathlib import Path
import argparse,os,shutil,sys,subprocess,json,re
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--source',required=True);p.add_argument('--data',required=True);p.add_argument('--papers',action='store_true');p.add_argument('--plan-only',action='store_true');a=p.parse_args()
assert re.fullmatch('[A-Za-z0-9_-]+',a.name),'Simple new run name required'
H=Path(__file__).resolve().parent;B=H.parents[1];dest=B/'sota_review'/a.name;run=B/'_archive'/a.name
assert dest.resolve().is_relative_to((B/'sota_review').resolve()) and run.resolve().is_relative_to((B/'_archive').resolve())
commands=[['analyse_xgb.py',s] for s in ['freeze','main_models','threshold_analysis','model_comparison','ablations','sensitivity','shap_analysis','intervals']]+[['more_intervals.py'],['prepare_plot_data.py'],['analyse_xgb.py','verify']]
if a.papers:commands += [['paper_comparison/prepare.py'],['paper_comparison/fit.py','freeze']]+[['paper_comparison/fit.py',s] for s in ['main_trees','kang_trees','main_lstm','kang_lstm','chung']]+[['paper_comparison/evaluate.py',s] for s in ['main','kang','chung']]
print(json.dumps({'new_results':str(dest),'new_private_cache':str(run),'commands':commands},indent=2))
if a.plan_only:raise SystemExit(0)
assert not dest.exists() and not run.exists(),'Use an unused name; existing evidence is never overwritten'
source=Path(a.source).resolve();assert (source/'src/twrisk/features/dynamics.py').exists(),'Feature source must include225 inputs'
assert Path(a.data).exists(),'Data directory is required'
dest.mkdir(parents=True);run.mkdir(parents=True);(dest/'paper_comparison').mkdir()
for src in H.glob('*.py'):shutil.copyfile(src,dest/src.name)
for src in (H/'paper_comparison').glob('*.py'):shutil.copyfile(src,dest/'paper_comparison'/src.name)
(dest/'paper_comparison/reused_controls.json').write_text('{}\n',encoding='utf8')
env=os.environ.copy();env.update(TWR_SOURCE=str(source),TWDATA_HOME=str(Path(a.data).resolve()),XGB225_RUN_DIR=str(run),PYTHONDONTWRITEBYTECODE='1')
for cmd in commands:subprocess.run([sys.executable,'-B',*cmd],cwd=dest,env=env,check=True)
