"""Exact binary64 endpoint piercing witnesses, for the offline oracle only."""
from fractions import Fraction
import numpy as np


def exact_piercing(a,b,x,y,z):
    def exact(r):
        return [Fraction.from_float(float(d)) for d in r]
    def minus(a,b):
        return [s-t for s,t in zip(a,b)]
    def det(a,b,c):
        return sum(a[j]*(b[(j+1)%3]*c[(j+2)%3]-b[(j+2)%3]*c[(j+1)%3]) for j in range(3))
    a,b,x,y,z=map(exact,(a,b,x,y,z))
    u,v,h,r=minus(y,x),minus(z,x),minus(a,b),minus(a,x)
    d=det(u,v,h)
    if d==0:return False
    s,t,f=det(r,v,h)/d,det(u,r,h)/d,det(u,v,r)/d
    return 0<s and 0<t and s+t<1 and 0<f<1


def first_piercing(positions,faces):
    # The filter only proposes an example. Lack of a witness is inconclusive.
    edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    allowed=~(edges[:,None,:,None]==faces[None,:,None,:]).any(axis=(2,3))
    i,j=np.nonzero(allowed)
    for step,x in enumerate(positions):
        a,b=x[edges[i]].transpose(1,0,2)
        t,u,v=x[faces[j]].transpose(1,0,2)
        r=a-t
        e1,e2=u-t,v-t
        d=b-a
        p=np.cross(d,e2)
        q=np.cross(r,e1)
        def dot(l,r):
            return np.einsum('ij,ij->i',l,r)
        det=dot(e1,p)
        fac=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1.e-13)
        s,tau,z=dot(r,p)*fac,dot(d,q)*fac,dot(e2,q)*fac
        ok=(s>0)&(tau>0)&(tau+s<1)&(z>0)&(z<1)
        for k in np.flatnonzero(ok):
            edge,tri=edges[i[k]],faces[j[k]]
            if exact_piercing(*x[edge],*x[tri]):
                return dict(frame=step,edge=edge.tolist(),face=tri.tolist())
    return None
