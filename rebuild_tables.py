"""Reconstruct seven numerical evidence tables and the selected hyperparameters from frozen records, not from raw acquisitions."""
from pathlib import Path
import argparse, csv, io, json
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
OUT=args.out.resolve()
if OUT.exists():raise SystemExit('Choose a new output directory; archived evidence is immutable.')
OUT.mkdir(parents=True)
SRC=ROOT/'source_aggregates'
def js(path):return json.loads((SRC/path).read_text())
def rows(path):return list(csv.DictReader((SRC/path).open()))
def emit(name,data):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
j=js('evaluation.json'); b=js('benign.json'); a=j['analyses']['ALL']; e=a['extended']; assert j['confirmatory_valid'] and b['confirmatory_valid']
assert all(n==30 for n in j['config_counts'].values()) and len(j['config_counts'])==6 and b['n_runs']==30
assert a['n_population_rows']==9454
def short(s):return '|'.join(s.split('|')[:2])
labels={'B_SCHED_OBS':'Schedule comparator','M1':'Telemetry Transformer','M2':'Static-context Transformer','M3':'History-summary Transformer','M4':'Dynamic-state Transformer','RF':'Random Forest','XGB':'XGBoost','GRU':'GRU','LSTM':'LSTM','RF_DT_N':'Random Forest + state','XGB_DT_N':'XGBoost + state','GRU_DT_N':'GRU + state','LSTM_DT_N':'LSTM + state'}
order=list(labels)
profiles={'F1':'Metadata','F2':'Restricted'}
def key(m,p):return m+'|'+p
def dec(path):return {short(r['cell']):r for r in rows(path) if r['policy']=='decision'}
threshold=dec('ALL__threshold_calibration.csv'); event=dec('ALL__events_operational.csv'); benign={short(k):v['decision'] for k,v in b['cells'].items()}
phase={r['cell']:r for r in rows('B3_phase_alignment_26_cells.csv')}
assert len(threshold)==len(event)==len(benign)==len(phase)==26
cell=[]
for m in order:
 for p in profiles:
  k=key(m,p); f=threshold[k]; v=event[k]; w=benign[k]; d=phase[k]
  assert abs(float(f['auprc_point'])-a['cells_auprc'][k])<1e-12
  assert abs(float(d['episodes_per_hour_J7'])-w['episodes_per_hour'])<0.006 and int(d['episodes_J7'])==w['alarm_episodes']
  assert int(v['observable'])==int(v['eligible'])==1437
  assert int(f['tp'])+int(f['fn'])==3281
  cell.append(dict(model=labels[m],profile=profiles[p],auprc=float(f['auprc_point']),auroc=float(f['auroc']),precision=float(f['precision']),recall=float(f['recall']),f1=float(f['f1']),brier_raw=float(f['brier_raw']),brier_cal=float(f['brier_cal']),ece_raw=float(f['ece_raw']),ece_cal=float(f['ece_cal']),observable_events=int(v['observable']),eligible_events=int(v['eligible']),prediction_anticipated=int(v['op_DEMONSTRATED']),prediction_anticipation=float(v['op_demo_global']),episode_anticipated=int(v['epi_op_DEMONSTRATED']),episode_anticipation=float(v['epi_op_demo_global']),prediction_median_lead_s=float(v['lead_op_median_s']),prediction_conservative_median_lead_s=float(v['lead_op_conservative_median_s']),episode_median_lead_s=float(v['epi_lead_op_median_s']),benign_eligible_hours=w['eligible_hours'],benign_episodes=w['alarm_episodes'],benign_episodes_per_hour=w['episodes_per_hour'],benign_ci_lo=w['ci95_run_bootstrap_ratio_of_sums'][0],benign_ci_hi=w['ci95_run_bootstrap_ratio_of_sums'][1],positive_time_fraction=float(d['time_in_alarm_frac']),positive_intervals_per_hour=float(d['alarm_intervals_per_h']),positive_active_fraction=float(d['alarm_frac_active']),positive_low_fraction=float(d['alarm_frac_low'])))
emit('table_all_26_model_profile_results.csv',cell)
families={'PRIMARY_18':'Primary','DTEXT_8':'Secondary confirmatory','EXPL_M4_vs_DTN_8':'Exploratory: state-augmented comparisons','EXPL_BSCHED_4':'Exploratory: schedule comparator'}
contrasts=[]
for fam,desc in families.items():
 rr=rows('ALL__'+fam+'.csv')
 assert len(rr)==len(a['families'][fam]['pairs'])
 for r,v in zip(rr,a['families'][fam]['pairs']):
  assert (r['a'],r['b'],r['profile'])==(v['a'],v['b'],v['profile'])
  stats=v['STRAT_FIXED']
  assert all(abs(float(r[k])-stats[z])<1e-12 for k,z in [('diff','diff'),('p_holm','p_holm'),('p_two_sided','p_two_sided')])
  assert abs(float(r['ci95_lo'])-stats['ci95'][0])<1e-12 and abs(float(r['ci95_hi'])-stats['ci95'][1])<1e-12
  contrasts.append(dict(family=desc,model_a=labels[r['a']],model_b=labels[r['b']],profile=profiles[r['profile']],**{k:float(r[k]) for k in ['auprc_a','auprc_b','diff','ci95_lo','ci95_hi','p_two_sided','p_holm']},B_valid=int(r['B_valid'])))
emit('table_all_38_paired_contrasts.csv',contrasts)
sens=[]
for name,an in j['analyses'].items():
 for fam,desc in families.items():
  for v in an['families'][fam]['pairs']:
   q=v['STRAT_FIXED'];sens.append(dict(analysis=name,family=desc,model_a=labels[v['a']],model_b=labels[v['b']],profile=profiles[v['profile']],diff=q['diff'],ci95_lo=q['ci95'][0],ci95_hi=q['ci95'][1],p_holm=q['p_holm'],B_valid=q['B_valid']))
emit('table_sensitivity_all_contrasts.csv',sens)
secondary=[]
for task,v in a['families']['SECONDARY_EXPLORATORY'].items():
 for r in v.get('pairs',[]):
  q=r['STRAT_FIXED'];secondary.append(dict(task=task,model_a=labels[r['a']],model_b=labels[r['b']],n_rows=v['n_rows'],diff=q['diff'],ci95_lo=q['ci95'][0],ci95_hi=q['ci95'][1],p_holm=q['p_holm']))
emit('table_secondary_task_contrasts.csv',secondary)
tte=rows('ALL__tte.csv')
for r in tte:
 m,p=r.pop('model_profile').split('|');r['model']=labels[m];r['profile']=profiles[p]
emit('table_time_to_event.csv',tte)
tau=[]
for k,v in e['tau_sensitivity'].items():
 for c,value in v['auprc_point'].items():
  m,p=short(c).split('|');tau.append(dict(tolerance=k,eligible_rows=v['n_eligible'],prevalence=v['prevalence'],model=labels[m],profile=profiles[p],auprc=value))
emit('table_temporal_tolerance.csv',tau)
lat=[]
for k,v in e['latency_bounded_ms']['all'].items():
 n=int(k[1:]);lat.append(dict(scenario=(n+1)//2,concurrent_benign='Yes' if n%2==0 else 'No',**v))
emit('table_latency_ms.csv',lat)

# Manuscript Table I: selected candidates from frozen TRAINING-only CV.
# The seven numerical evidence CSVs above are unchanged in v1.0.1.
config = ROOT/'training/config'
registry = {(r['family'], r['profile']): r['model_id']
            for r in json.loads((ROOT/'provenance/selected_models.json').read_text())}
assert len(registry) == 24
paths = {k: 'training/config/'+k+'/hp_selection.json'
         for k in ('classical','neural','transformer','dt_extension')}
selections = {k: json.loads((ROOT/p).read_text()) for k,p in paths.items()}
additional = {'B_SCHED_OBS':'Observed schedule regularities', 'M1':'None',
              'M2':'Static context', 'M3':'History summaries',
              'M4':'Static and dynamic context'}
settings = []
for m in order:
 for p in profiles:
  if m == 'B_SCHED_OBS':
   settings.append(dict(model=labels[m], profile=profiles[p], additional_information=additional[m],
                        candidate_id='', selected_hyperparameters_json='{}',
                        selection_file='', selection_key='', model_id=''))
   continue
  if m in ('RF','XGB'):
   src='classical'; sk=f'{p}|event|{m}'
   record=selections[src]['selected'][sk]; hp=record['cand']; cid=record['cand_id']
  elif m.endswith('_DT_N'):
   src='dt_extension'; sk=f'{m}|{p}'
   record=selections[src][sk]; hp=record['cand']; cid=record['selected']
  elif m in ('M2','M3','M4'):
   src='transformer'; sk=f'{m}|{p}'
   record=selections[src][sk]; hp=record['hp']; cid=record['selected']
  else:
   src='neural'; sk=f'{"TF_noDT" if m == "M1" else m}|{p}'
   record=selections[src][sk]; hp=record['hp']; cid=record['selected']
  assert hp['cand_id'] == cid
  settings.append(dict(model=labels[m], profile=profiles[p],
                       additional_information=additional.get(m, 'Dynamic state' if m.endswith('_DT_N') else 'None'),
                       candidate_id=cid,
                       selected_hyperparameters_json=json.dumps({k:v for k,v in hp.items() if k != 'cand_id'}, sort_keys=True, separators=(',',':')),
                       selection_file=paths[src], selection_key=sk, model_id=registry[m,p]))
assert len(settings) == 26 and sum(bool(r['model_id']) for r in settings) == 24
emit('table_selected_hyperparameters.csv', settings)

print('REBUILT: 7 numerical tables + 1 selected-hyperparameter table, 26 cells, 38 contrasts')
