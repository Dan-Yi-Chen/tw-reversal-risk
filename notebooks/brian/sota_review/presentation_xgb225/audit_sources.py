from pathlib import Path
import csv,json,zipfile,xml.etree.ElementTree as E,hashlib,subprocess,argparse
H=Path(__file__).resolve().parent;ROOT=H.parents[3];p=argparse.ArgumentParser();p.add_argument('--pptx',type=Path,default=H/'deliverables/group_A_team_03_final_report_v8_XGBoost225.pptx');a=p.parse_args();ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'};checks=[]
def read(n,sub=''):return list(csv.DictReader((H/sub/(n+'.csv')).open(encoding='utf-8-sig')))
def find(data,**kw):return next(r for r in data if all(str(r[k])==str(v) for k,v in kw.items()))
def ok(name,test):assert test,name;checks.append(name)
with zipfile.ZipFile(a.pptx) as z:
 def txt(part):return '\n'.join(e.text or '' for e in E.fromstring(z.read(part)).findall('.//a:t',ns))
 texts={n:txt(f'ppt/slides/slide{n}.xml') for n in range(1,53)};notes={n:txt(f'ppt/notesSlides/notesSlide{n}.xml') for n in range(1,53)}
 def table(n):return [[ ''.join(e.text or '' for e in c.findall('.//a:t',ns)) for c in r.findall('a:tc',ns)] for r in E.fromstring(z.read(f'ppt/slides/slide{n}.xml')).findall('.//a:tbl/a:tr',ns)]
 ok('data_sources',all('FinMind' in texts[n] for n in [17,25,27]))
 ok('label_periods','Fixed on 2019–2023 data only' in texts[6] and '2016–2023 development' in texts[6])
 ok('event_notes',all(v in notes[27] for v in ['33999','1960','53.7%','53.6%','2026-11-17','除權除息計算結果表']))
 ok('completed_framework',all(v in notes[16] for v in ['D2','D3','D4','D5','已完成']))
 ok('draft_notes_removed','ZIP contains docs and figures only' not in notes[18] and 'responsibilities to be confirmed' not in texts[51]+notes[51])
 ok('old_0791_COVID_claim_removed','0.791 refers to COVID validation' not in '\n'.join(list(texts.values())+list(notes.values())) and 'validation-only' not in '\n'.join(notes.values()))
 ok('environment_attribution',table(29)[6][1]=='Not reportedMatplotlib 3.11.2' and 'Ryzen 7 7700' in texts[29] and 'native exact TreeSHAP' in texts[29])
 models=['XGBoost225','LightGBM225','Kang_XGBoost12','Kang_LSTM100','Chung_CatBoost225','Chung_CatBoostP22']
 for tr,model in zip(table(45)[1:7],models):
  r=find(read('main_metrics','paper_comparison'),model=model,period='pooled');ok('matched_'+model,tr[2:]==[f'{float(r[k]):.3f}' for k in ['auroc','ap','accuracy','precision','recall','f1','top20']])
 for tr,model in zip(table(46)[1:5],models[:4]):
  r=find(read('kang_metrics','paper_comparison'),model=model,period='pooled');ok('kang_'+model,tr[2:]==[f'{float(r[k]):.3f}' for k in ['weighted_auc','macro_f1','accuracy','timeout_auc','direction_auc']])
 for tr,model in zip(table(47)[1:6],['XGBoost225','LightGBM225','Chung_CatBoost225','Chung_CatBoostP22','rvol60_rule']):
  r=find(read('chung_summary','paper_comparison'),model=model,scope='all10folds');ok('chung_'+model,tr[2:]==[f'{float(r["auroc"]):.3f} ± {float(r["auc_std"]):.3f}']+[f'{float(r[k]):.3f}' if r[k] else '—' for k in ['ap','ks','brier','lift10','recall_fpr10_author']])
 ok('main_AUC_and_top20','0.578' in texts[31] and '1,572' in texts[34] and '62.9%' in texts[34])
 for r in read('source_index'):
  file=ROOT/r['repository_path'];ok('source_'+r['slide']+'_'+file.name,file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256'] and r['repository_path'] in notes[int(r['slide'])])
 ok('old_missing_reference_removed','original225/MARKET_CHECK.md' not in '\n'.join(notes.values()))
listed=subprocess.run(['git','-C',str(ROOT),'ls-files','--cached','--others','--exclude-standard','-z'],capture_output=True,check=True).stdout.decode('utf8').split('\0')
for r in read('source_index'):ok('git_eligible_'+r['repository_path'],r['repository_path'] in set(listed))
result={'pptx':str(a.pptx),'sha256':hashlib.sha256(a.pptx.read_bytes()).hexdigest(),'passed_checks':len(checks),'direct_source_references':len(read('source_index')),'all_sources_exist_match_sha_and_git_eligible':True,'remote_latest_main_verified':False,'remote_limitation':'GitHub connector404; no Git credential','push_and_pr_done':False,'checks':checks};(H/'source_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False))
