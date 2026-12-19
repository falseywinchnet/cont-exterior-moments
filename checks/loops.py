"""Full physical advance, separate audits after the trajectory has finished."""
from pathlib import Path
import numpy as np
import time,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.flights import layout
from shell import Shell,dot
from engine import NativeFlow
from checks.geometry import first_piercing
from checks.interval import audit
from checks.swept import witness,classify


def simulate(case,stagger=0.,slant=0.,seed=0,n=42,h=.025,detail=True,save=None,engine=NativeFlow,**kw):
    Y,t,x,v,R,high=layout(case,stagger,slant,seed)
    shell=Shell(Y,t,density=1.,shear=40.,bulk=40.,bend=.0005)
    solver=engine(shell,**kw)
    m=shell.mass
    f=shell.force(x)
    E=f[0]+.5*m@dot(v,v)
    frames=[x.copy()];rates=[v.copy()];strain=[f[0]]
    records=[];elapsed=0.;peak=0.;diss=0.;physical=0.;gap=[];loss=0.
    axis=R[2] if case=='book' else R[0]
    for j in range(n):
        start=time.perf_counter()
        x,v,f,s=solver.step(x,v,h,f)
        elapsed+=time.perf_counter()-start
        energy=f[0]+.5*m@dot(v,v)
        diss-=s['pulse']
        loss+=s['loss']
        peak=max(peak,abs((energy+diss)/E-1.))
        physical=max(physical,energy/E-1.)
        gap.append(float(((x[high::high+1]-x[::high+1])@axis).min()))
        frames.append(x.copy());rates.append(v.copy());strain.append(f[0])
        records.append(s)
    if hasattr(solver,'close'):solver.close()
    frames=np.array(frames)
    if save is not None:
        np.savez_compressed(save,x=frames,v=np.array(rates),f=t,h=h,Y=Y,m=m,R=R,
          trace=np.array([[s[name] for name in ['active','clock','amplitude','pulse','factor']] for s in records]),strain=strain)
    bad=first_piercing(frames,t)
    pos=None if not detail or bad else audit(frames,t)
    cross=None
    if bad or not pos or pos['unknown']:
        cross=next(((j,w)for j,(a,b)in enumerate(zip(frames,frames[1:]))if(w:=witness(a,b,t))),None)
    if pos and pos['unknown'] and cross is None:
        # Recheck only inconclusive drifts along the same recorded chord.
        # Dyadic subdivision never feeds back into the simulated trajectory.
        extra=[];unresolved=0
        for j,(a,b) in enumerate(zip(frames,frames[1:])):
            unit=audit(np.array([a,b]),t)
            if unit['unknown']:
                result,info=classify(a,b,t)
                if result!='separate':unresolved+=1
                extra.append(dict(step=j,result=result,proof=info))
        pos['coarse_unknown']=pos['unknown']
        pos['unknown']=unresolved
        pos['rechecked']=extra
    state='pierce' if bad else ('cross' if cross else ('pass' if pos and not pos['unknown'] else 'open'))
    def highwater(name):return max(s[name]for s in records)
    return dict(case=case,stagger=stagger,slant=slant,seed=seed,n=n,h=h,
         observed=min(gap),response=float(v[::high+1].mean(0)@axis),
         energy=float(peak),max_excess=float(physical),pulse_loss=float(diss/E),unresolved=float((diss-loss)/E),
         events=[j+1 for j,s in enumerate(records)if s['active']],totalMs=1000*elapsed,
         min_factor=min(s['factor']for s in records),pulse_gain=highwater('pulse'),residual=highwater('drift'),
         angular=highwater('angular'),momentum=highwater('momentum'),center=highwater('center'),
         geometry=state,piercing=bad,proof=pos,drift=cross)
