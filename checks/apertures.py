"""A moving patch meets a membrane or passes through a cut in it."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from shell import Shell,dot
from geometry import square,basis
from checks.swept import classify,witness
from checks.geometry import first_piercing


def aperture(seed,cut,side=1.):
    rng=np.random.default_rng(seed)
    Q=basis(rng.normal(size=3))
    a,t=square(4,4,2)
    if cut:
        hole=np.max(np.abs(a[t].mean(1)[:,:2]),axis=1)<1.
        t=t[~hole]
        live=np.bincount(t.ravel(),minlength=len(a))>0
        t=(np.cumsum(live)-1)[t]
        a=a[live]
    K=len(a)
    b,s=square(2,2,int(rng.integers(3)))
    b*=side/2.
    theta=rng.uniform(-.58,.58)
    u,w=np.cos(theta),np.sin(theta)
    b[:,:2]=b[:,:2]@np.array([[u,w],[-w,u]])
    b+=np.r_[rng.uniform(-.1,.1,2),.28]
    x=np.vstack((a,b))@Q
    v=np.zeros_like(x)
    v[K:]=-1.65*Q[2]
    t=np.vstack((t,s+K))
    return x,v,t,K,Q


def aperture_trial(seed,cut,api,chart=True,kind='support',pitch=.18,side=1.,save=None,detail=True,h=.32):
    x,v,t,K,Q=aperture(seed,cut,side)
    cfg=engine.config(h=h,chart=chart,kind=kind,pitch=pitch,gap=.032)
    m=Shell(x,t)
    with engine.Plan(x,m.mass,t,api=api,capacity=engine.Capacity(480000,92000,240000,200000))as plan:
        y,w,r=plan.run(x,v,cfg)
    state,cert=classify(x,y,t,detail=detail)
    control=witness(x,x+h*v,t)
    residual=float(np.max(abs(y-x-h*v)))
    if save is not None:np.savez_compressed(save,x=x,v=v,t=t,m=m.mass,h=h,y=y,w=w,Q=Q,k=K)
    return dict(seed=seed,cut=cut,n=len(x),sheet=K,side=side,chart=chart,kind=kind,pitch=pitch,geometry=state,
         proof=cert,free=control,drift=residual,world_dv=float(abs(w[:K]).max()),
         average=float((w[K:]@Q[2]).mean()),**r.record())
