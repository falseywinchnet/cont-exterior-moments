"""Integer Christoffel bounds for projected separations."""
from math import comb


def lift(x,y,K):
    degree=2*K+1
    a=[1];b=[1]
    for _ in range(1,degree):
        a.append(x*a[-1]);b.append(y*b[-1])
    return [u*v for u in a for v in b]


def moment(a,b,t,k,p):
    # (a-r)^p (b-l)^p in powers of source l,r.
    degree=2*k+1
    left=[(-1)**i*comb(p,i)*b**(p-i) for i in range(p+1)]
    right=[(-1)**i*comb(p,i)*a**(p-i) for i in range(p+1)]
    return sum(u*sum(v*t[i*degree+j] for j,v in enumerate(right)) for i,u in enumerate(left))


def test(a,b,t,k):
    M=[t[0]]+[moment(a,b,t,k,i) for i in range(1,2*k+1)]
    return bound(M,k)


def bound(M,k):
    n,u,v=M[:3]
    if n==0:return True
    if n<0 or v<0:raise ValueError('invalid measure')
    if u>0 and u*u>(n-1)*v:return True
    if k==1 or u<=0:return False
    w,z=M[3:5]
    D=v*z-w*w
    if D<=0:return False
    A=u*z-v*w
    B=u*w-v*v
    if A>=0 and B>=0 and A*u-B*v>(n-1)*D:return True
    if k==2:return False
    q,r=M[5:7]
    # Adjugate of the 3x3 Hankel matrix, with no call to a root finder.
    aa=z*r-q*q;ab=z*q-w*r;ac=w*q-z*z
    bb=v*r-z*z;bc=z*w-v*q;cc=D
    det=v*aa+w*ab+z*ac
    if det<=0:return False
    p0=aa*u+ab*v+ac*w
    p1=ab*u+bb*v+bc*w
    p2=ac*u+bc*v+cc*w
    return p0>=0 and p1<=0 and p2>=0 and (p0*u+p1*v+p2*w)>(n-1)*det
