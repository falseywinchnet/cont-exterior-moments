"""Offline exact witnesses for crossing over linear drifts."""
import numpy as np
from checks.geometry import first_piercing
from checks.interval import audit


def exact_foreign(x,y,indices,lo,hi,den):
    # The chord between two binary64 arrays is evaluated by integer arithmetic.
    v=[float(z).as_integer_ratio() for z in np.array([x[indices],y[indices]]).ravel()]
    common=max(d for n,d in v)
    p=np.array([a*(common//b)for a,b in v],dtype=object).reshape(2,4,3)

    def pose(k):return p[0]*(den-k)+p[1]*k
    def oriented(a,b,c):
        return [a[(j+1)%3]*(b[(j+2)%3]-c[(j+2)%3])
                +b[(j+1)%3]*(c[(j+2)%3]-a[(j+2)%3])
                +c[(j+1)%3]*(a[(j+2)%3]-b[(j+2)%3]) for j in range(3)]
    def height(z):
        v,a,b,c=z
        return sum(i*j for i,j in zip(v-a,oriented(a,b,c)))
    def interior(z):
        v,a,b,c=z
        return np.array([oriented(a,b,v),oriented(b,c,v),oriented(c,a,v)],object)
    a,b=pose(lo),pose(hi)
    A,B=height(a),height(b)
    if A*B>=0:return False
    c0,c2=interior(a),interior(b)
    # Twice the middle Bernstein coefficient of the quadratic minor.
    c1=interior(a+b)-c0-c2
    test=np.concatenate([c0,c1,c2])
    return bool((test>0).all(0).any() or (test<0).all(0).any())


def witness(x,y,t):
    # The floating-point filter only proposes stencils. A successful
    # certificate is checked against the exact trajectory above.
    n=len(x)
    first,second=np.where(~(np.arange(n)[:,None,None]==t[None,:,:]).any(2))
    ids=np.column_stack((first,t[second]))
    z0=x[ids]; dz=y[ids]-z0
    def val(s):
        p,a,b,c=(z0+dz*s).transpose(1,0,2)
        return np.einsum('ij,ij->i',p-a,np.cross(b-a,c-a))
    prev=val(0.)
    steps=8
    for p in range(steps):
        q=p+1
        fin=val(q/steps)
        good=np.flatnonzero((prev*fin<=0)&(prev!=fin))
        if len(good)>0:
            root=(p+prev[good]/(prev[good]-fin[good]))/steps
            r,a,b,c=(z0[good]+root[:,None,None]*dz[good]).transpose(1,0,2)
            normal=np.cross(b-a,c-a)
            def scalar(u,v):
                return np.einsum('ij,ij->i',np.cross(u,v),normal)
            minimum=np.minimum.reduce([scalar(b-a,r-a),scalar(c-b,r-b),scalar(a-c,r-c)])
            for j in np.flatnonzero(minimum>0.)[:16]:
                who=ids[good[j]]
                for k in (1,2,4,8,16,32,64):
                    den=steps*k
                    index=int(root[j]*den)
                    low=max(index-1,0);high=min(index+2,den)
                    if exact_foreign(x,y,who,low,high,den):
                        return dict(v=int(who[0]),face=who[1:].tolist(),lo=low,hi=high,den=den)
        prev=fin
    return None


def classify(x,y,t,detail=True):
    hit=first_piercing(y[None],t)
    if hit:return 'endpoint',hit
    if not detail:return 'unchecked',None
    w=witness(x,y,t)
    if w:return 'crossed',w
    for n in (1,4,16):
        nodes=np.linspace(x,y,n+1)
        result=audit(nodes,t)
        if not result['unknown']:
            return 'separate',dict(parts=n,**result)
    return 'unknown',None
