"""Several disconnected, simultaneous impacts, with independent velocities."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.incidences import generate
import engine


def group(seed,kind,driver=engine.solve,count=4,delta=.021):
    h=.1
    m=[];v=[];x=[];t=[];edges=[];expected_x=[];expected_v=[]
    for j in range(count):
        data,expected=generate(seed+93*j,kind,delta)
        base=np.array([3.0*j,0.,0.])-data['x'].mean(axis=0)
        index=sum(map(len,v))
        m.append(data['m'])
        t.append(index+data['t'])
        edges.append(index+data['segments'])
        x.append(base+data['x'])
        # Keep the approach and change the common velocity of each trial.
        d=data['v']*data['h']
        off=np.array([.015*j,.01*(j%2),.035*j])-np.mean(d,axis=0)
        v.append((d+off)/h)
        inc=(expected['v']-data['v'])*data['h']*2./(1.+data['e'])
        expected_x.append(x[-1]+d+off+(1.-expected['time'])*inc)
        expected_v.append(v[-1]+inc/h)
    s=driver(np.vstack(x),np.vstack(v),np.vstack(t),np.concatenate(m),h,
             segments=np.vstack(edges),channels=kind,gap=delta,pitch=.28)
    return dict(dv=float(np.max(abs(s.v-np.vstack(expected_v)))),dx=float(np.max(abs(s.x-np.vstack(expected_x)))),
                gain=s.outgoing-s.incoming,L=s.angular,p=s.momentum)
