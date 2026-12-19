"""Parallel, independently triangulated panels. No matched nodes are supplied."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geometry import square,basis


def assembly(seed,number=2,side=3.,separation=.72,regular=False,axis=False):
    rng=np.random.default_rng(seed)
    Q=basis([0.,0.,1.] if axis else rng.normal(size=3))
    blocks=[];facets=[];marks=[];start=0
    for j in range(number):
        n,m=(3,3) if regular else rng.integers(3,7,2)
        x,t=square(n,m,split=j%2)
        if not regular:
            u,v=np.abs(x[:,:2]).T
            interior=(u<n/2)&(v<m/2)
            x[interior,:2]+=rng.uniform(-.24,.24,(interior.sum(),2))
        x[:,:2]*=np.array([side/n,side/m])
        x[:,2]=(j-.5*(number-1))*separation
        blocks.append(x@Q)
        facets.append(t+start)
        marks.append(x[:,2])
        start+=len(x)
    z=np.concatenate(marks)
    x=np.vstack(blocks)
    t=np.vstack(facets)
    x+=rng.uniform(-2,2,3)
    return x,t,z,Q
