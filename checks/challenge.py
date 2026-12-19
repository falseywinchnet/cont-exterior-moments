"""Independent geometry and analytic checks. No assertions about thin contacts by sight."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geometry import square,basis
from shell import Shell

FAMILIES=('flush','slide','angle','wave')


def prepare(group,index,base=631417):
    rng=np.random.default_rng(base+1024*FAMILIES.index(group)+index)
    v=rng.uniform(.3,4.)
    tgap=rng.uniform(.42,.68)
    cells=[];faces=[];rates=[];start=0
    Q=basis(rng.normal(size=3))
    for k in (-1.,1.):
        nx,ny=map(int,rng.integers(3,6,size=2))
        p,t=square(nx,ny,split=int(rng.integers(3)))
        internal=(abs(p[:,0])<nx/2)&(abs(p[:,1])<ny/2)
        p[internal,:2]+=rng.uniform(-.2,.2,(internal.sum(),2))
        p[:,:2]*=[3./nx,3./ny]
        if group!='flush':
            theta=rng.uniform(-.7,.7)
            s,c=np.sin(theta),np.cos(theta)
            p[:,:2]=p[:,:2]@np.array([[c,-s],[s,c]])+rng.uniform(-.33,.33,2)
        p[:,2]=k*tgap*.5
        vel=np.zeros_like(p)
        vel[:,2]=-k*v
        if group in ('angle','wave'):
            r=rng.uniform(-.08,.08,2)
            p[:,2]+=p[:,:2]@r
            vel[:,:2]=rng.uniform(-.24,.24,2)*v
        if group=='wave':
            p[:,2]+=.046*np.sin(p[:,0]*1.7+p[:,1]*2.3+rng.uniform(-1.,1.))
            vel+=rng.uniform(-.12,.12,vel.shape)*v
        cells.append(p@Q)
        rates.append(vel@Q)
        faces.append(t+start)
        start+=len(p)
    x=np.vstack(cells);u=np.vstack(rates);t=np.vstack(faces)
    shell=Shell(x,t)
    # Both plates start in separate height intervals even for random slopes.
    k=len(cells[0])
    if (x[:k]@Q[2]).max()>=(x[k:]@Q[2]).min():
        raise ValueError("initial vertical separation lost")
    h=tgap*rng.uniform(.57,.89)/v
    return x,u,t,shell.mass,shell.area,h,Q,k
