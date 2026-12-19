"""Reference layouts. They have no relationship to a grid in world space."""
import numpy as np


def square(n=3,m=None,split=0):
    if m is None:m=n
    y,x=np.indices((m+1,n+1))
    pos=np.stack((x-.5*n,y-.5*m,0*x),2).reshape(-1,3)
    ij=(x+(n+1)*y)[:-1,:-1].ravel()
    a=ij;b=a+1;c=a+n+1;d=c+1
    f=np.stack((a,b,c,b,d,c),1)
    g=np.stack((a,b,d,a,d,c),1)
    which=(split if split in (0,1) else (x+y)[:-1,:-1].ravel()%2)
    return pos,np.where(np.broadcast_to(which,a.shape)[:,None],f,g).reshape(-1,3)


def basis(normal):
    n=np.asarray(normal,float);n=n/np.linalg.norm(n)
    r=np.array([1.,0.,0.]) if abs(n[0])<.86 else np.array([0.,1.,0.])
    u=np.cross(n,r);u/=np.linalg.norm(u)
    return np.array([u,np.cross(n,u),n])
