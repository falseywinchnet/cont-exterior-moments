"""Optional additive separation certificate. No force or step imports this file.

Axes merely propose integer inequalities. Spatial page values are nine
moments. The per-corner correction uses addresses in the input topology.
"""
from pathlib import Path
import sys
import itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chain import boundary


def boxes(lo,hi):
    sizes=hi-lo+1
    count=np.prod(sizes,axis=1)
    stop=np.cumsum(count)
    code=np.repeat(np.arange(len(lo)),count)
    if not len(code):return code,np.empty((0,3),np.int64)
    g=np.arange(len(code))-(stop-count)[code]
    a,b,c=sizes[code].T
    q=np.column_stack((g//(b*c),g//c%b,g%c))
    return code,lo[code]+q

SCALE=2**20
PAD=2
AXES=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1],
               [0,1,1],[0,1,-1],[1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1]],np.int64)


def covector(x):
    # The computation selecting a direction is entirely outside the proof.
    x=np.asarray(x,float)
    peak=np.max(abs(x),axis=-1,keepdims=True)
    z=np.rint((8192./np.maximum(1.,peak))*x).astype(np.int64)
    assert abs(z).max()<=8192
    return z


def hulls(a,b,ids):
    return np.concatenate((a[ids],b[ids]),axis=1)


def corners(q):
    k=q.shape[1]//2
    mid=q[:,:k]+q[:,k:]
    dirs=[]
    if k>=2:
        for j in range(1 if k==2 else 3):
            d=(mid[:,j]-mid[:,(j+1)%k]).astype(float)
            for axis in np.eye(3):dirs.append(covector(np.cross(d,axis)))
    if k==3:
        e1=(mid[:,1]-mid[:,0]).astype(float)
        e2=(mid[:,2]-mid[:,0]).astype(float)
        n=np.cross(e1,e2)
        dirs.extend([covector(n),covector(np.cross(n,e1)),covector(np.cross(n,e2)),covector(np.cross(n,e1-e2))])
    return dirs


def cells(q,extent):
    # A rejected cell is strictly beyond a support slab of the entire
    # enlarged chord hull. Both inequalities are exact signed-integer ones.
    start=(q.min(1)-PAD)//extent
    end=(q.max(1)+PAD)//extent
    sizes=end-start+1
    if np.sum(np.prod(sizes,axis=1,dtype=object))>8000000:raise ValueError('certificate workspace')
    who,ijk=boxes(start,end)
    centers=extent*(2*ijk+1)
    for v in corners(q):
        span=np.abs(v).sum(1)
        side=np.einsum('ijk,ik->ij',q,v)
        test=np.einsum('ij,ij->i',v[who],centers)
        radius=span[who]*(extent+2*PAD)
        keep=(test+radius>=2*side.min(1)[who])&(test-radius<=2*side.max(1)[who])
        who=who[keep];ijk=ijk[keep];centers=centers[keep]
    return who,ijk


def immersion(q):
    # Triangle signed area in a fixed projected direction. Its three
    # Bernstein coefficients are lower bounded against independent
    # endpoint errors of <= PAD in each coordinate.
    a,b,c,d,e,f=q.transpose(1,0,2)
    u,v,w,z=b-a,c-a,e-d,f-d
    n=covector(np.cross(u.astype(float),v.astype(float)))
    def minor(p,r):
        # Bound coefficients in binary64 only to propose n. Products here
        # use unbounded integers in the last contraction.
        h=np.cross(p,r).astype(object)
        uncertainty=4*PAD*(abs(p).max(1)+abs(r).max(1)+2*PAD)
        return (h*n.astype(object)).sum(1)-uncertainty.astype(object)*abs(n).sum(1)
    return bool(np.all(minor(u,v)>0) and np.all(minor(w,z)>0) and np.all(minor(u,z)+minor(w,v)>0))


def pack(lo,hi):
    return (1,lo,hi,lo*hi,lo*lo,hi*hi,lo*lo*hi,lo*hi*hi,lo*lo*hi*hi)


def positive(a,b,m):
    n,l,r,lr,l2,r2,llr,lrr,llrr=m
    if n==0:return True
    if n<0:raise ArithmeticError('negative remaining measure')
    first=n*a*b-a*l-b*r+lr
    second=n*a*a*b*b-2*a*b*(a*l+b*r)+a*a*l2+b*b*r2+4*a*b*lr-2*a*llr-2*b*lrr+llrr
    if second<0:raise ArithmeticError('negative moment')
    return first>0 and first*first>(n-1)*second


def plus(target,z):
    for j in range(9):target[j]+=z[j]


def cover(q,ids,extent):
    who,keys=cells(q,extent)
    return ids,who,[tuple(map(int,a)) for a in keys]
