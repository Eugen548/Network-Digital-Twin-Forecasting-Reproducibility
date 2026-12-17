#!/usr/bin/env python3
"""Offline replay of accepted numerical inputs; never a new confirmatory gate."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'evaluator/tools'))
import j7_eval as E
import j7_ext as X
import j7_b0 as B

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fail(cond,msg):
    if not cond: raise ValueError(msg)
def verify(root):
    expected={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);p=Path(n)
        fail(not p.is_absolute() and '..' not in p.parts and n not in expected,'invalid manifest path')
        expected[n]=h
    got={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS'}
    fail(got==set(expected),'manifest population mismatch')
    for n,h in expected.items():
        p=root/n;fail(p.resolve().is_relative_to(root) and not p.is_symlink() and sha(p)==h,'file hash mismatch: '+n)

def bind(root,name,b0=False):
    c=read(root/'inputs'/name)
    fail(c['mode']=='OFFLINE_NUMERICAL_RECOMPUTATION','not an offline derivative')
    def path(value):
        p=root/value
        fail(not Path(value).is_absolute() and p.resolve().is_relative_to(root) and p.is_file(),'nonportable input')
        return str(p.resolve())
    k='captured_population' if b0 else 'admitted_population'
    c[k]=path(c[k])
    for r in c['runs']:
        for k in ('results','gt','run_result','resources'):
            if k in r:r[k]=path(r[k])
        if 'node_stats' in r:r['node_stats']={k:path(v) for k,v in r['node_stats'].items()}
    return c
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',required=True,type=Path,help='extracted prospective_numeric directory')
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--workers',type=int,default=2)
    a.add_argument('--point-only',action='store_true',help='quick AUPRC and coverage check, plus full B0 bootstrap')
    args=a.parse_args();d=args.data.resolve();verify(d)
    C=bind(d,'CONFIG.json');D=bind(d,'B0_CONFIG.json',True)
    cells=E.all_cells();fail(sorted(cells)==sorted(C['pins']['registry_cells']),'registry mismatch')
    E.CONF=True # strict numerical checks; the confirmatory CLI/documentary gate is NOT invoked
    E.CUT_DOM=C['cutoff_domain']
    fail(len({r['run_id'] for r in C['runs']})==180 and len(C['runs'])==180,'wrong population')
    E.reconcile(C['runs'],C['admitted_population'],{'C'+str(i):30 for i in range(1,7)},'C1-C6')
    S=E.load_stats(str(ROOT/'evaluator/vendor/j4_stats.py'),C['pins']['j4_stats_sha256'])
    info=[]
    for r in C['runs']:
        rows,gt,*_=E.load_run(r,cells);acc=E.grid_accounting(r,rows)
        fail(acc['consistent'],'grid mismatch')
        fail((r['r2_status']=='R2_COMPLETE' and not acc['miss']) or (r['r2_status']=='R2_EDGE_MISS' and acc['miss'] and set(acc['miss_positions'])<={'first','last'}),'R2 status mismatch')
        info.append(dict(run_id=r['run_id'],cutoffs=[x['c'] for x in rows],grid=r['grid'],gt_n=len(gt),configuration=r['configuration']))
    X.integrity(info)
    fail(E.c16_missing_total(C['runs'])==19,'missing slots mismatch')
    args.out.mkdir(parents=True,exist_ok=False)
    b=B.run_b0(D,confirmatory=True);b['j6_total_reconciliation']=B.j6_total(C,b,True)
    b.update(mode='OFFLINE_NUMERICAL_RECOMPUTATION',confirmatory_valid=False)
    (args.out/'B0.json').write_text(json.dumps(b,indent=2)+'\n')
    pops={'ALL':C['runs'],'EXCL_EDGE_MISS':[r for r in C['runs'] if r['r2_status']!='R2_EDGE_MISS'],'EXCL_COMPANION_V1':[r for r in C['runs'] if r['companion']!='v1'],'EXCL_09402':[r for r in C['runs'] if '09402' not in r['run_id']],'VALID_ON_TIME_ONLY':C['runs']}
    out=dict(mode='OFFLINE_NUMERICAL_RECOMPUTATION',confirmatory_valid=False,documentary_gate_rerun=False,point_only=args.point_only,analyses={})
    for name,runs in pops.items():
        print('Recomputing',name,flush=True)
        if args.point_only:
            R,_,_,coverage,*_=E.build_population(runs,cells,name=='VALID_ON_TIME_ONLY')
            y=np.array([r['lab']['y_event'] for r in R]);w=np.ones(len(y))
            result=dict(coverage=coverage,cells_auprc={f'{m}|{p}':S['wauprc_fixed'](y,np.array([r['cells'][E.cell_id(m,p)][0] for r in R]),w) for m in E.MODELS9+E.DTN for p in E.PROFILES})
        else:
            result=E.run_all(S,runs,cells,10000,args.workers,extended=name=='ALL',restrict_on_time=name=='VALID_ON_TIME_ONLY',B_ci=2000)
        out['analyses'][name]=result
        (args.out/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
    print('OFFLINE_NUMERICAL_RECOMPUTATION_COMPLETE')
if __name__=='__main__':main()
