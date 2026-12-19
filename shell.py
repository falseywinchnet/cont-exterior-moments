"""Independent NumPy evaluation of reference geometry and strain."""
import numpy as np


def dot(a,b):return np.sum(a*b,axis=-1)


class Shell:
    """The material only sees input faces, including at free rims and cuts.

    The undeformed coordinates may be embedded in 3D. The constitutive
    density uses the actual metric on each individual material triangle.
    """
    def __init__(self,rest,faces,density=1.,shear=24.,bulk=48.,bend=.003):
        t=np.asarray(faces)
        Y=np.asarray(rest,float)
        n=len(Y)
        if t.dtype.kind not in 'iu' or t.ndim!=2 or t.shape[1]!=3 or t.min()<0 or t.max()>=n:raise ValueError("invalid faces")
        y=Y[t]
        a,b=y[:,1]-y[:,0],y[:,2]-y[:,0]
        length=np.linalg.norm(a,axis=1)
        area=np.linalg.norm(np.cross(a,b),axis=1)
        if not np.all(area>1.e-12):raise ValueError("degenerate reference triangle")
        # Triangular rest metric factor gives a local orthonormal tangent basis.
        J=np.zeros((len(t),2,2))
        J[:,0,0]=1/length
        J[:,1,0]=-dot(a,b)/(length*area)
        J[:,1,1]=length/area
        self.J=J
        self.JT=J.swapaxes(1,2)
        self.area=.5*area
        self.t=t
        self.n=n
        self.mu,self.K,self.bend=shear,bulk,bend
        self.mass=density*np.bincount(t.ravel(),np.repeat(self.area/3,3),minlength=n)
        if self.mass.min()<=0:raise ValueError("all degrees of freedom must carry mass")
        self.inverse=1./np.bincount(t.ravel(),minlength=n)
        self.reference=Y

    def force(self,x):
        y=x[self.t]
        u,v=(self.J@(y[:,1:]-y[:,:1])).transpose(1,0,2)
        n=np.cross(u,v)
        J=np.sqrt(dot(n,n))
        if J.min()<=1.e-10:raise ValueError("degenerate triangle")
        strain=dot(u,u)+dot(v,v)-2.
        energy=.5*self.area@(self.mu*(strain-2*np.log(J))+self.K*(J-1.)**2)
        normal_grad=n*((self.K*(J-1.)-self.mu/J)*self.area/J)[:,None]
        if self.bend:
            mean=np.zeros_like(x)
            for col in self.t.T:np.add.at(mean,col,n)
            mean*=self.inverse[:,None]
            delta=n[:,None,:]-mean[self.t]
            variance=delta*self.inverse[self.t,None]
            normal_grad+=self.bend*variance.sum(1)
            energy+=.5*self.bend*(delta*variance).sum()
        du=self.mu*self.area[:,None]*u+np.cross(v,normal_grad)
        dv=self.mu*self.area[:,None]*v+np.cross(normal_grad,u)
        g=self.JT@np.stack([du,dv],axis=1)
        out=np.zeros_like(x)
        np.add.at(out,self.t[:,0],g[:,0]+g[:,1])
        np.add.at(out,self.t[:,1],-g[:,0])
        np.add.at(out,self.t[:,2],-g[:,1])
        return float(energy),out
