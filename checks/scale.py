"""Paired field resolution study. The final seed block is kept separate."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PANEL_SEED=5719301
FOLD_SEED=739783
from checks.loops import simulate
from checks.challenge import prepare,FAMILIES
from checks.swept import witness,classify
import engine


def panel(g,i,api,kind='support',pitch=.18,gap=.03,seed=PANEL_SEED,detail=True,save=None,chart=True):
    x,v,t,m,_,h,Q,k=prepare(g,i,seed)
    with engine.Plan(x,m,t,api=api,capacity=engine.Capacity(280000,46000,230000,92000)) as op:
        settings=engine.config(pitch=pitch,h=h,gap=gap,kind=kind,chart=chart)
        y,w,r=op.run(x,v,settings)
    state,proof=classify(x,y,t,detail)
    if save is not None:np.savez_compressed(save,x=x,v=v,t=t,m=m,h=h,y=y,w=w,Q=Q,k=k)
    return dict(group=g,trial=i,seed=seed,geometry=state,proof=proof,pitch=pitch,kind=kind,
            h=h,free=witness(x,x+h*v,t),recoil=float(m[:k]@(w[:k]@Q[2])/(m[:k]@(v[:k]@Q[2]))),
            energy=r.final/r.initial,**r.record())


def folds(seed=FOLD_SEED,count=16):
    for case in ['coil','book']:
        for j in range(count):
            number=seed+(case=='book')*1024+j
            rng=np.random.default_rng(number)
            shift=rng.uniform(-.5,.5)
            slant=rng.uniform(-.32,.32) if case=='book' else (0. if j%4 else .23)
            yield case,shift,slant,number
