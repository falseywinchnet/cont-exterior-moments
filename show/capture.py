"""Self-contained native recordings used by the figures and the interactive replay."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.apertures import aperture
from checks.stacks import stack
import engine
from checks.flights import layout
from checks.geometry import first_piercing
from checks.interval import audit
from checks.swept import classify
from geometry import square
from shell import Shell,dot
from engine import Plan,Capacity,config
from folds import coil,book

OUT=ROOT/'show'/'data'
OUT.mkdir(exist_ok=True)


def run(name,rest,t,x,v,R,K,h=.025,steps=42,pitch=.18,gap=.04,channels='plve',bend=.0005,e=1.,audit_result=True):
    body=Shell(rest,t,density=1.,shear=40.,bulk=40.,bend=bend)
    frames=[x.copy()];time=[];energies=[];events=[];states=[]
    cfg=config(pitch=pitch,gap=gap,h=h,channels=channels,kind='support',e=e,chart=True)
    cap=Capacity(3600000,136000,220000,123000)
    with Plan(rest,body.mass,t,capacity=cap,bend=bend)as p:
        for j in range(steps):
            x,v,r=p.run(x,v,cfg,True)
            if r.responses:events.append(j+1)
            states.append([r.initial,r.final,r.loss,r.amplitude,r.angular,r.responses,r.pressure_time])
            frames.append(x.copy())
    f=np.asarray(frames)
    s=np.array(states)
    neg=first_piercing(f,t)
    extra=[]
    if audit_result and not neg:
        proof=audit(f,t)
        if proof['unknown']:
            for j,(a,b) in enumerate(zip(f,f[1:])):
                z=classify(a,b,t)
                if z[0]!='separate':extra.append([j,z])
    else:proof=None
    E=s[0,0]
    err=float(np.max(abs((s[:,1]+np.cumsum(s[:,2]))/E-1.)))
    result=dict(name=name,first=neg,events=events,proof=proof,unresolved=extra,error=err,
        loss=float(np.sum(s[:,2])/E),input=E,step=h)
    print(name,len(x),len(events),events[:6],neg,len(extra),round(err,7),flush=True)
    np.savez_compressed(OUT/(name+'.npz'),x=f,t=t,R=R,k=K,h=h,rest=rest,history=s)
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    return result


def collision(n=9,m=6,amplitude=.17,shear=.23):
    y,t=square(n,m,split=2)
    a,b=square(n,m,split=0)
    N=len(y)
    rest=np.vstack([y,a])
    mesh=np.vstack([t,b+N])
    p=np.repeat([-1.,1.],N)
    x=rest.copy()
    x[:,2]=.63*p
    x[N:,:2]+=[.34,.14]
    v=np.zeros_like(x)
    u=2.*x[:,0]/n;w=2.*x[:,1]/m
    v[:,2]=-p*(1.15+amplitude*np.cos(2.1*u+1.4*w))+.08*np.sin(3*u-w)
    v[:,1]=shear*p
    return rest,mesh,x,v,np.eye(3),N


def cut(name,open):
    x,v,t,k,Q=aperture(1693,open)
    return run(name,x.copy(),t,x,v,Q,k,h=.01,gap=.032)


if __name__=='__main__':
    for flag in [False,True]:
        stack(engine.load(),'single',.01,8,0,flag,save=OUT/('stack-%d.npz'%flag))
    cut('intact',False)
    cut('aperture',True)
    run('return',*layout('book',-.4521547359719339,-.13278446702502877,3168207)[:5],14)
    run('closing',*layout('coil',-.05107734648234663,0.,3167205)[:5],11)
    run('failure',*layout('coil',.40475835660043136,0.,3167183)[:5],11)
    run('impact',*collision(),h=1./80.,steps=96,bend=.012)
