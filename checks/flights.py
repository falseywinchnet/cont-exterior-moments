"""Self-contact of a single material strip, with matched and staggered meshes."""
import numpy as np
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geometry import basis
from folds import book,coil


def layout(case,stagger=0.,slant=0.,seed=0):
    Y,t,x,v=book(slant=slant) if case=='book' else coil(offset=slant)
    high=13 if case=='book' else 10
    drift=stagger*Y[:,0]/high
    Y[:,1]+=drift;x[:,1]+=drift
    R=np.eye(3)
    if seed:
        rng=np.random.default_rng(seed)
        R=basis(rng.normal(size=3))
        x=x@R;v=v@R
    return Y,t,x,v,R,high
