"""Synchronous C ABI for the native material and free-flight engines."""
from pathlib import Path
from types import SimpleNamespace
import ctypes as C
import weakref
import numpy as np
from chain import boundary

size=C.c_size_t
real=C.c_double
key=C.c_uint32
D=C.POINTER(real)
I=C.POINTER(key)
BASE=Path(__file__).resolve().parent


class Mesh(C.Structure):
    _fields_=[('nodes',size),('faces',size),('edges',size),('rim',size),
              ('face_ids',I),('edge_ids',I),('rim_ids',I),('rest',D),('mass',D),
              ('shear',real),('bulk',real),('bend',real)]


class Configuration(C.Structure):
    _fields_=[('pitch',real),('gap',real),('step',real),('restitution',real),
              ('phase',real*3),('channels',C.c_uint),('span',C.c_uint),('chart',C.c_uint)]


class Capacity(C.Structure):
    _fields_=[(t,size)for t in ('voxels','sites','emissions','forces')]


class Statistics(C.Structure):
    _fields_=[(t,size)for t in ('voxels','peak_sites','writes','peak_emissions','rows','responses','byte_capacity')]+[
        (t,real)for t in ('initial','final','loss','lower_loss','amplitude','fraction',
                          'pressure_time','momentum','angular','center','normal_pitch')]

    def record(self):return {name:getattr(self,name) for name,_ in self._fields_}


def load(path=BASE/'build/libthin.so'):
    api=C.CDLL(str(path))
    api.thin_create.restype=C.c_void_p
    api.thin_create.argtypes=[C.POINTER(Mesh),C.POINTER(Capacity)]
    api.thin_destroy.restype=None
    api.thin_destroy.argtypes=[C.c_void_p]
    for routine in (api.thin_material,api.thin_flight):
        routine.restype=C.c_int
        routine.argtypes=[C.c_void_p,C.POINTER(Configuration),size,D,D,D,D,C.POINTER(Statistics)]
    return api


def config(pitch=.18,gap=.04,h=.025,e=1.,phase=(.216,.415,.735),channels='plve',kind='support',chart=True):
    if not set(channels)<=set('plve') or kind not in ('support','cov') or len(phase)!=3:
        raise ValueError('unsupported channel, response or phase')
    bits=sum(1<<'plve'.index(s)for s in set(channels))
    return Configuration(pitch,gap,h,e,(real*3)(*phase),bits,int(kind=='support'),int(chart))


def array(values,shape):
    a=np.ascontiguousarray(values,dtype=np.float64)
    if a.shape!=shape:raise ValueError(f'expected {shape}, received {a.shape}')
    return a


def ids(values,width,n):
    raw=np.asarray(values)
    if raw.ndim!=2 or raw.shape[1]!=width or raw.dtype.kind not in 'iu' or (raw.size and (raw.min()<0 or raw.max()>=n)):
        raise ValueError('invalid material simplex')
    return np.ascontiguousarray(raw,dtype=np.uint32)


class Plan:
    def __init__(self,rest,mass,faces,edges=None,rim=None,*,shear=40.,bulk=40.,bend=.0005,
                 capacity=None,api=None):
        n=len(rest)
        self.n=n
        self.ptr=None
        self.api=load() if api is None else api
        a=array(rest,(n,3))
        b=array(mass,(n,))
        t=ids(faces,3,n)
        if edges is None or rim is None:
            e,r=boundary(t)
            if edges is None:edges=e
            if rim is None:rim=r
        s=ids(edges,2,n);u=ids(rim,2,n)
        mesh=Mesh(n,len(t),len(s),len(u),t.ctypes.data_as(I),s.ctypes.data_as(I),u.ctypes.data_as(I),
                  a.ctypes.data_as(D),b.ctypes.data_as(D),shear,bulk,bend)
        if capacity is None:
            capacity=Capacity(256000,20000,70000,50000)
        self.ptr=self.api.thin_create(C.byref(mesh),C.byref(capacity))
        if not self.ptr:raise ValueError('native plan unavailable for this material or capacity')
        self._cleanup=weakref.finalize(self,self.api.thin_destroy,self.ptr)

    def close(self):
        if self.ptr:
            self._cleanup()
            self.ptr=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def run(self,x,v,settings,material=False):
        if self.ptr is None:raise ValueError('closed plan')
        x=array(x,(self.n,3))
        v=array(v,(self.n,3))
        y=np.empty_like(x);w=np.empty_like(v)
        measure=Statistics()
        op=self.api.thin_material if material else self.api.thin_flight
        rc=op(self.ptr,C.byref(settings),self.n,x.ctypes.data_as(D),v.ctypes.data_as(D),
              y.ctypes.data_as(D),w.ctypes.data_as(D),C.byref(measure))
        if rc:raise ArithmeticError(('','invalid arguments','capacity exceeded','numerical range','allocation')[rc])
        return y,w,measure


def solve(x,v,t,m,h,e=1.,segments=None,rim=None,**kw):
    if segments is not None and rim is None:rim=segments
    cfg=config(h=h,e=e,**kw)
    with Plan(x,m,t,segments,rim,capacity=Capacity(2000000,12000,18000,12000)) as op:
        y,w,r=op.run(x,v,cfg)
    return SimpleNamespace(x=y,v=w,angular=r.angular,center=r.center,momentum=r.momentum,
                    incoming=r.initial,outgoing=r.final,coverage=r.responses,time=r.pressure_time,stats=r)


class NativeFlow:
    """Adapter used by the independent trajectory audit.

    This adapter separately remeasures strain. Native timings call
    thin_material directly and do not include the independent audit.
    """
    def __init__(self,shell,pitch=.18,gap=.04,e=1.,channels='plve',kind='support',phase=(.216,.415,.735),
                 api=None,capacity=None,chart=True):
        self.shell=shell
        self.settings=config(pitch,gap,.025,e,phase,channels,kind,chart)
        self.native=Plan(shell.reference,shell.mass,shell.t,shear=shell.mu,bulk=shell.K,bend=shell.bend,api=api,capacity=capacity)

    def close(self):self.native.close()

    def step(self,x,v,h,force):
        self.settings.step=h
        y,z,r=self.native.run(x,v,self.settings,True)
        last=self.shell.force(y)
        log=dict(active=r.responses,clock=r.pressure_time,amplitude=r.amplitude,pulse=-r.loss,loss=r.lower_loss,
                 factor=r.fraction,drift=r.lower_loss-r.loss,momentum=r.momentum,angular=r.angular,center=r.center)
        return y,z,last,log
