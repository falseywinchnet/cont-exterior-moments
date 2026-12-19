"""A prescribed tangential translation is an observable, never a solver input."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.plates import assembly
from shell import Shell
import engine


def glide(api,seed,pitch=.18,kind='support',gap=.04,opening=.041,normal=0.,slide=.42,chart=True,channels='plve'):
    x,t,z,Q=assembly(seed,separation=opening,side=3.)
    m=Shell(x,t).mass
    side=np.sign(z)
    velocity=-normal*Q[2]+slide*Q[1]
    v=side[:,None]*velocity
    cfg=engine.config(pitch=pitch,gap=gap,h=.5,kind=kind,chart=chart,channels=channels)
    with engine.Plan(x,m,t,api=api,capacity=engine.Capacity(300000,33000,125000,84000)) as op:
        p,w,r=op.run(x,v,cfg)
    after=w-v
    a=side>0
    rate=m[a]@after[a]/m[a].sum()
    height=float((p[a]@Q[2]).min()-(p[~a]@Q[2]).max())
    return dict(seed=int(seed),pitch=pitch,kind=kind,gap=gap,opening=opening,normal=normal,
                slide=slide,chart=chart,peak_tangent=float(abs(after@Q[:2].T).max()),
                mean_tangent=float(np.linalg.norm(rate@Q[:2].T)),mean_reaction=float(rate@Q[2]),
                minimum_height=height,**r.record())
