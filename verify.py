"""Verify the supplied run records and rerun finite algebra and recording checks."""
import json
from pathlib import Path
import numpy as np

from checks.laws import algebra
from checks.geometry import exact_piercing
from checks.interval import audit
from checks.polynomial import lift, moment, test

ROOT = Path(__file__).resolve().parent


def require(ok, description):
    if not ok:
        raise ValueError(description)


def read(name):
    return json.loads((ROOT / 'evidence' / (name + '.json')).read_text())


def theorem_controls():
    import random
    require(algebra() == read('algebra'), 'additive rank or interval control')
    rng = random.Random(4572)
    for order in (1, 2, 3):
        for i in range(3500):
            l, h = sorted(rng.sample(range(30), 2))
            intervals = [sorted(rng.sample(range(-150, 150), 2))
                         for j in range(rng.randrange(1,12))]
            values = [(l-b)*(h-a) for a,b in intervals]
            tensor = list(map(sum, zip(*[lift(a,b,order) for a,b in intervals])))
            for d in range(1, 2*order+1):
                require(moment(l,h,tensor,order,d) == sum(x**d for x in values), 'moment expansion')
            ok = test(l,h,tensor,order)
            require(not ok or min(values)>0, 'false separation')
            if len(set(values)) <= order:
                require(ok == (min(values)>0), 'distinct values')
    print('The rational rank witnesses and integer polynomial controls agree.')


def records():
    isolated = read('binary')
    batched = read('simultaneous')
    require(len(isolated)==1536 and len(batched)==96, 'flight corpus')
    require(max(x['jump'] for x in isolated) < 1.e-6, 'normal response')
    require(max(x['dv'] for x in batched) < 1.e-9, 'simultaneous impulse')
    for row in read('slip'):
        if row['normal']<=0:
            require(row['responses']==0, 'spurious sticking')
        else:
            require(abs(row['pressure_time']-.625)<1.e-10, 'glide clock')
            require(row['peak_tangent']<1.e-4, 'glide pressure')
    for row in read('holes'):
        require(row['geometry']=='separate', 'aperture')
        require((row['responses']==0)==row['cut'], 'boundary response')
    for row in read('stacks'):
        if row['chart']:
            require(row['margin']>0 and row['unused']==0, 'eight-layer result')
    panels=read('panels')+read('confirmation-panels')
    require(len(panels)==384, 'panel count')
    for row in panels:
        require(row['geometry']=='separate' and row['proof']['unknown']==0, 'panel separation')
        require(row['free'] is not None, 'free control')
    folds=read('folds')+read('confirmation-folds')
    require(len(folds)==128, 'strip count')
    extra=read('stronger')
    for row in folds:
        require(row['start']['unknown']==0, 'initial embedding')
        require(row['residual']<1.e-9 and row['angular']<1.e-9, 'mechanical balance')
        if row['geometry']=='pierce':
            require(min(row['monitor'])<=row['piercing']['frame'], 'crossing without field warning')
        elif row['geometry']=='pass':
            require(row['proof']['unknown']==0, 'missing oracle evidence')
        higher=[s['step'] for s in extra if s['seed']==row['seed']]
        require(higher==row['monitor'], 'stronger test did not cover unresolved steps')
    print(f"{len(panels)} panel strikes, {sum(x['geometry']=='pass' for x in folds)}/{len(folds)} whole strips certified")
    for i in (0,1,2):
        left=[x for x in extra if x['proof'][i]]
        drifts=42*len(folds)-len(left)
        chains=len(folds)-len(set(x['seed'] for x in left))
        print(f"Order {i+1}   local implications {drifts}   whole strips {chains}")
    fine=read('refine')
    for scale in (2,4):
        cases=[q for q in fine if q['n']==42*scale]
        require(len(cases)==128,'time sensitivity coverage')
        require([q['seed'] for q in cases]==[q['seed'] for q in folds],'time sensitivity identities')
        require(all(abs(q['n']*q['h']-1.05)<1.e-12 for q in cases),'matched horizon')
        require(max(q['residual'] for q in cases)<1.e-8,'finite strain bound')
        print(f"Step ratio 1/{scale}   {sum(q['geometry']=='pass' for q in cases)}/128 certified")
    costs=read('cost')['rows']
    require(len(costs)==294, 'timing repetitions')
    for z in costs:
        if z['mode']=='polarized':
            require(z['dv']<1.e-5, 'exact transfer agreement on benchmark')
    print('Mechanical records, negative controls and timing shapes agree.')


def recordings():
    for name in ['intact','aperture','closing','failure','return','impact']:
        stem=ROOT/'show'/'data'/name
        with np.load(stem.with_suffix('.npz')) as traces:
            x,t=traces['x'],traces['t']
        if name=='failure':
            require(exact_piercing(*x[38,[11,12]],*x[38,[10,21,20]]), 'missed the recorded piercing')
            require(audit(x[:38],t)['unknown']==0, 'unresolved approach to piercing')
        else:
            require(audit(x,t)['unknown']==0, 'recording '+name)
    print('Five saved motions separated. The negative example pierces at pose 38.')


if __name__=='__main__':
    theorem_controls()
    records()
    recordings()
