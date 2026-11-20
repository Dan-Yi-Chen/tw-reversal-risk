"""Validate the portable team bundle using only the Python standard library."""
from pathlib import Path
import argparse,csv,hashlib,json,math,re
ROOT=Path(__file__).resolve().parents[2];TEAM=ROOT/'team';DATA=TEAM/'data'
def read(n):
    with (DATA/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-13),(a,b)
def check(write=False):
    sets=json.loads((DATA/'feature_sets.json').read_text(encoding='utf-8'));catalog=read('feature_catalog.csv');assert len(catalog)==len({r['feature'] for r in catalog})==90
    for key,count in [('original66',66),('legacy32',32),('selected20',20)]:
        assert len(sets[key]['features'])==count
        assert [r['feature'] for r in catalog if r[key]=='True']==sets[key]['features']
    assert len(set(sets['legacy32']['features'])&set(sets['selected20']['features']))==15
    assert all(r['formula'] and r['family_zh'] for r in catalog)
    yearly=read('yearly_metrics.csv');index={(r['year'],r['model']):r for r in yearly};assert len(index)==18
    for r in read('yearly_coverage.csv'):assert int(r['events'])==int(r['mature_events'])+int(r['unavailable_labels'])
    for name,years in [('complete_year_averages.csv',['2024','2025']),('three_period_averages.csv',['2024','2025','2026'])]:
        for r in read(name):
            for col,source in [('mean_auroc','auroc'),('mean_ap','pr_auc'),('mean_top20','top20_rate')]:
                vals=[index[(y,r['model'])][source] for y in years]
                if all(v!='' for v in vals):close(r[col],sum(map(float,vals))/len(vals))
    for r in read('paired_intervals.csv'):
        years=[r['period']] if r['period'] in ['2024','2025','2026'] else ['2024','2025'] if r['period']=='2024--2025' else ['2024','2025','2026']
        for column,source in [('delta_auroc','auroc'),('delta_ap','pr_auc'),('delta_top20','top20_rate')]:close(r[column],sum(float(index[(y,'selected')][source])-float(index[(y,r['reference'])][source]) for y in years)/len(years))
        assert float(r['auroc_lo'])<=float(r['delta_auroc'])<=float(r['auroc_hi'])
    for p in [ROOT/'README.md',*TEAM.rglob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if not target.startswith(('https:','http:','#')):assert (p.parent/target.split('#')[0]).resolve().exists(),(str(p),target)
    for stem in ['00_research_journey','01_results_overview','02_features_and_scope']:
        for suffix in ['png','svg']:assert (TEAM/f'{stem}.{suffix}').stat().st_size>10000
    svg=(TEAM/'01_results_overview.svg').read_text(encoding='utf-8');assert 'team/data/yearly_metrics.csv' in svg and 'team/03_experiment_details.md' in svg
    svg=(TEAM/'02_features_and_scope.svg').read_text(encoding='utf-8');assert 'team/data/feature_catalog.csv' in svg and 'team/04_feature_catalog.md' in svg
    assert all(('<!-- '+n+' -->') in svg for n in sets['legacy32']['features'])
    assert all(next(r for r in catalog if r['feature']==n)['label_zh'] in (TEAM/'04_feature_catalog.md').read_text(encoding='utf-8') for n in sets['legacy32']['features'])
    assert len(sets['exploratory32']['features'])==32 and len(set(sets['exploratory32']['features'])&set(sets['legacy32']['features']))==18
    history=json.loads((DATA/'historical_feature_sets.json').read_text(encoding='utf-8'));assert len(history['early27']['features'])==27 and len(history['early27_path5']['features'])==32
    evidence=read('research_evidence.csv');assert len(evidence)==74 and len({r['phase'] for r in evidence})>=10
    for r in evidence:
        original=json.loads(r['source_match_json']);expected=next((original[k] for k in ['auroc','mean_auroc','other_year_mean_auroc'] if original.get(k) not in ['',None]),None)
        if r['phase']=='跨年合併期間敏感度':expected=original['candidate_mean_auroc']
        if expected is not None:close(r['auroc'],expected)
    svg=(TEAM/'00_research_journey.svg').read_text(encoding='utf-8');assert 'team/05_research_story.md' in svg and 'team/data/research_evidence.csv' in svg
    files={p.relative_to(TEAM).as_posix():sha(p) for p in TEAM.rglob('*') if p.is_file() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts}
    if write:
        value={'prepared_date':'2026-10-31','purpose':'Self-contained full research narrative,complete named features and frozen validation results;no new training','checks':{'research_evidence_rows_74':True,'complete_selected32_names_on_figure':True,'all_first_reader_documents_linked':True,'feature_catalog_90':True,'feature_sets_66_32_20':True,'legacy32_selected20_overlap_15':True,'yearly_metric_rows_18':True,'coverage_and_equal_year_averages_recomputed':True,'all_paired_interval_points_recomputed':True,'relative_document_links_valid':True,'source_paths_written_on_both_figures':True},'files_sha256':files}
        (TEAM/'MANIFEST.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest=json.loads((TEAM/'MANIFEST.json').read_text(encoding='utf-8'));assert files==manifest['files_sha256']
    print(f'PASS: {len(files)} team files;74 historical evidence rows;complete32 named onfigure;90-feature catalog;averages,interval points,all links andhashes.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write-manifest',action='store_true');check(p.parse_args().write_manifest)
