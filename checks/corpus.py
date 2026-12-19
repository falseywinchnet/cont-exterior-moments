"""Write a host-endian replay stream of calls for standalone sanitizer tests.

Run only against a local build on the host that consumes the stream.
The C++ tests recompute the receipts and mechanical outputs.
"""
from pathlib import Path
import sys,struct
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from chain import boundary
from checks.incidences import trial
from checks.coexist import group
from checks.scale import FAMILIES,panel,folds
from checks.frozen import PANELS,FOLDS
from checks.flights import layout
from checks.slip import glide
from checks.stacks import stack
from checks.apertures import aperture_trial
from shell import Shell


class Capture(engine.Plan):
    def __init__(self,rest,mass,faces,edges=None,rim=None,**kw):
        if edges is None or rim is None:
            left,right=boundary(faces)
            if edges is None:edges=left
            if rim is None:rim=right
        super().__init__(rest,mass,faces,edges,rim,**kw)
        self.shape=(rest,mass,faces,edges,rim)
        self.law=(kw.get('shear',40.),kw.get('bulk',40.),kw.get('bend',.0005))

    def run(self,x,v,settings,material=False):
        y,w,r=super().run(x,v,settings,material)
        rest,mass,faces,edges,rim=self.shape
        counts=(len(x),len(faces),len(edges),len(rim),int(material),r.voxels,
                r.peak_sites,r.peak_emissions,r.rows,settings.channels,settings.span,settings.chart)
        terms=(*self.law,settings.pitch,settings.gap,settings.step,settings.restitution,*settings.phase)
        stream.write(struct.pack('=12I10d',*counts,*terms))
        for a in [faces,edges,rim]:stream.write(np.asarray(a,dtype=np.uint32).tobytes())
        for a in [rest,mass,x,v,y,w]:stream.write(np.asarray(a,dtype=np.float64).tobytes())
        return y,w,r


def suite():
    api=engine.load()
    for grade in 'plve':
        for gap in [.04,1.e-5,1.e-7]:
            for neg in [False,True]:
                for j in range(64):trial(4391+j,grade,gap,neg)
        for j in range(24):group(9135+j,grade)
    for cat in FAMILIES:
        for j in range(64):panel(cat,j,api,seed=PANELS,detail=False)
    for name in ['focus','alternate','single','overtake']:
        for s in [.12,.01,.0001,.000001]:
            for chart in (False,True):
                for j in [0,8,21,4523,67533,5741]:stack(api,name,s,8,j,chart)
    for n,z in [(0.,.041),(.32,.24),(-.1,.041)]:
        for pitch in [.18,.32,.50]:
            for j in range(12):glide(api,42196+j,pitch,normal=n,opening=z)
    for cut in (False,True):
        for j in range(16):aperture_trial(1693+j,cut,api,detail=False)
    for args in folds(FOLDS,32):
        rest,t,x,v,_,_=layout(*args)
        material=Shell(rest,t,density=1.,shear=40.,bulk=40.,bend=.0005)
        cfg=engine.config()
        with engine.Plan(rest,material.mass,t,api=api,capacity=engine.Capacity(360000,55000,120000,70000))as p:
            for j in range(42):x,v,_=p.run(x,v,cfg,True)


if __name__=='__main__':
    engine.Plan=Capture
    with (ROOT/'build'/'cases.bin').open('wb')as stream:
        suite()
        stream.write(struct.pack('=I',0))
        print('replay bytes',stream.tell())
