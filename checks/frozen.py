"""Predeclared validation blocks for the frozen operator.

The development seeds are in scale.py. The two constants here are disjoint
from them and are used unchanged for all retained validation tables.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from checks.scale import panel,folds,FAMILIES
from checks.loops import simulate
from checks.interval import audit
from checks.clipped import test

PANELS=20261731
FOLDS=3167182


def write(stem,rows):
    (ROOT/'evidence'/f'{stem}.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')


def panels(api,seed=PANELS,stem='',count=64):
    rows=[]
    for group in FAMILIES:
        group_rows=[panel(group,j,api,seed=seed)for j in range(count)]
        rows.extend(group_rows)
        print(group,len(group_rows),sum(r['free'] is not None for r in group_rows),
              sum(r['geometry']=='separate'for r in group_rows),flush=True)
        write(stem+'panels',rows)


def strips(api,seed=FOLDS,stem='',count=32):
    rows=[]
    cap=engine.Capacity(360000,55000,120000,70000)
    for args in folds(seed,count):
        filename=ROOT/'build'/('strip-'+str(args[-1])+'.npz')
        r=simulate(*args,kind='support',pitch=.18,engine=engine.NativeFlow,api=api,
                   chart=True,capacity=cap,save=filename)
        # The polynomial certificate and the exhaustive integer oracle
        # inspect the recorded samples. Neither supplies a mechanical input.
        with np.load(filename)as q:
            x,t=q['x'],q['f']
        r['start']=audit(np.stack([x[0],x[0]]),t)
        if r['start']['unknown']:raise ArithmeticError('initial pose not certified')
        measures=[test(a,b,t)for a,b in zip(x,x[1:])]
        r['monitor']=[i+1 for i,s in enumerate(measures)if not s['ok']]
        r['emissions']=sum(sum(s.get('emissions',[])) for s in measures)
        r['remaining']=sum(sum(s.get('unresolved',[])) for s in measures)
        if not r['monitor'] and r['geometry']in ('pierce','cross'):
            raise ArithmeticError('contradiction')
        rows.append(r)
        print(r['case'],r['seed'],r['geometry'],len(r['monitor']),r['residual'],flush=True)
        write(stem+'folds',rows)


if __name__=='__main__':
    api=engine.load()
    panels(api)
    strips(api)
