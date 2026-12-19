"""Synchronized and partial planar arrivals with independently auditable layers."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geometry import square,basis
from shell import Shell
import engine


def slab(x,y,normal,layers):
    # Certify the actual binary64 frames. The integer-normal map is constant
    # over the chord, and powers of two scale every binary coordinate exactly.
    a=2**48
    direction=np.rint((2**44)*normal).astype(np.int64).astype(object)
    if max(np.max(abs(x)),np.max(abs(y)))>16:raise ValueError("outside slab proof domain")
    best=2**124
    for z in (x,y):
        q=np.rint(z*a).astype(np.int64).astype(object)
        height=(q@direction).reshape(layers,-1)
        m=(height.min(1)[1:]-height.max(1)[:-1]).min()
        best=min(best,int(m)-int(abs(direction).sum()))
    return best


def stack(api,kind,spacing,layers,seed=0,chart=True,pitch=.2,arrival=.665,n=2,save=None):
    y,t=square(n,n,2)
    ids=np.arange(layers)
    normal=np.eye(3)
    seed=int(seed)
    rng=np.random.default_rng(seed)
    if seed:normal=basis(rng.normal(size=3))
    z=(ids-(layers-1)*.5)*spacing
    advance=np.zeros_like(z)
    truth=np.zeros_like(z)
    if kind=='single':
        advance[:2]=np.array([.5,-.5])*spacing/arrival
        truth=-advance
    elif kind=='overtake':
        advance[0]=spacing/arrival
        truth[1]=advance[0]
    elif kind=='alternate':
        advance=(.5-ids%2)*spacing/arrival
        truth=-advance
    elif kind=='focus':
        advance=-z/arrival
        truth=-advance
    else:raise ValueError(kind)
    h=.125
    x=np.vstack([y+[0.,0.,a] for a in z])@normal
    v=np.repeat(advance/h,len(y))[:,None]*normal[2]
    target=np.repeat(truth/h,len(y))[:,None]*normal[2]
    f=np.vstack([t[:,::(-1)**j]+j*len(y)for j in ids])
    shell=Shell(x,f)
    m=shell.mass
    settings=engine.config(pitch,spacing*1.e-6,h,phase=rng.uniform(.05,.95,3),kind='support',chart=chart)
    with engine.Plan(x,m,f,capacity=engine.Capacity(250000,30000,160000,160000),api=api)as op:
        a,b,r=op.run(x,v,settings)
    # Strict rigid displacement along the supplied validation normal over
    # the entire chord follows from disjoint slab ranges at its ends.
    if save is not None:
        np.savez_compressed(save,x=x,y=a,v=v,w=b,m=m,f=f,R=normal,h=h,layers=layers,spacing=spacing)
    z1=(a@normal[2]).reshape(layers,-1)
    gap=(z1.min(1)[1:]-z1.max(1)[:-1]).min()
    peak=np.max(abs(advance/h))
    unused=np.repeat((advance==0.)&(truth==0.),len(y))
    return dict(layers=layers,kind=kind,spacing=spacing,seed=seed,chart=chart,arrival=arrival,
                margin=slab(x,a,normal[2],layers),gap_ratio=float(gap/spacing),dv=float(abs(b-target).max()/peak),
                unused=float(abs(b[unused]).max(initial=0.)/peak),loss=r.loss/r.initial,
                reads=r.writes,voxels=r.voxels,normal_pitch=r.normal_pitch,
                angular=r.angular,momentum=r.momentum,responses=r.responses)
