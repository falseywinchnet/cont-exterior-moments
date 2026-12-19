"""Algebraic and physical controls independent of any measured timings."""
from pathlib import Path
import json,sys,random
from fractions import Fraction
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from checks.fieldproof import positive,plus,pack
from checks.incidences import trial
from checks.coexist import group
from checks.slip import glide
from checks.stacks import stack
from checks.apertures import aperture_trial
from checks.frozen import write


def rank(a):
    # Small rational Gaussian elimination on dense integer witnesses.
    vectors=[[Fraction(int(v))for v in row]for row in a]
    n=0
    for j in range(len(vectors[0])):
        i=next((k for k in range(n,len(vectors))if vectors[k][j]),None)
        if i is None:continue
        vectors[i],vectors[n]=vectors[n],vectors[i]
        v=vectors[n]
        for k in range(n+1,len(vectors)):
            row=vectors[k]
            q=row[j]/v[j]
            if q:vectors[k]=[s-q*t for s,t in zip(row,v)]
        n+=1
    return n


def algebra():
    rng=np.random.default_rng(329716)
    a,b=rng.integers(-5,6,size=(2,42,3))
    t=np.column_stack((b-a,np.cross(a,b)))
    M=t.T@t
    raw=np.roll(t,3,axis=1)@t.T
    f=t[:,:,None]*t[:,None,:]
    independent=rank(f.reshape(len(t),-1))
    if independent!=20 or np.any(np.diag(raw)):raise AssertionError('Pluecker rank')
    if (raw*raw).sum()!=(M*np.roll(M,(3,3),axis=(0,1))).sum():raise AssertionError('Frobenius')
    a,b=rng.integers(-3,4,size=(2,42,3))
    u=np.column_stack((b-a,np.cross(a,b)))
    def products(x,y):
        return (x[:,:,None]*y[:,None,:]).reshape(len(x),-1)
    static=products(t[:,:3],t)
    moving=products(u[:,:3],t)
    ranks=[rank(static),rank(moving),rank(np.hstack([static,moving]))]
    if ranks!=[14,18,32]:raise AssertionError('paired rank')
    Q=t.T@u
    contrast=int((raw*(np.roll(u,3,axis=1)@u.T)).sum())
    if contrast!=int((Q*np.roll(Q,(3,3),axis=(0,1))).sum()):raise AssertionError('polarization')
    rs=random.Random(271329)
    count=0;cert=0
    for n in range(1,10):
        for j in range(5000):
            a,b=sorted(rs.sample(range(-15,42),2))
            intervals=[sorted(rs.sample(range(-100,100),2))for _ in range(n)]
            signs=[(a-r)*(b-l)for l,r in intervals]
            m=[0]*9
            for l,r in intervals:plus(m,pack(l,r))
            ok=positive(a,b,m)
            scalar=sum(signs)>0 and sum(signs)**2>(n-1)*sum(q*q for q in signs)
            if ok!=scalar or (ok and min(signs)<=0):raise AssertionError('moment bound')
            count+=1;cert+=int(ok)
    return dict(rank=independent,axis_ranks=ranks,polarization=contrast,groups=count,certified=cert)


def controls(api):
    isolated=[];simultaneous=[]
    for grade in 'plve':
        for gap in [.04,1.e-5,1.e-7]:
            for negative in (False,True):
                isolated.extend(trial(4391+j,grade,gap,negative)for j in range(64))
        for j in range(24):
            simultaneous.append(dict(kind=grade,seed=9135+j,**group(9135+j,grade)))
    write('binary',isolated)
    write('simultaneous',simultaneous)
    print('single',len(isolated),max(a['jump']for a in isolated),max(a['timing']for a in isolated),
          'batch',max(a['dv']for a in simultaneous),flush=True)
    rows=[]
    for n,z in [(0.,.041),(.32,.24),(-.1,.041)]:
        for p in [.18,.32,.50]:
            rows.extend(glide(api,42196+j,p,normal=n,opening=z)for j in range(12))
    write('slip',rows)
    hits=[r for r in rows if r['normal']>0.]
    print('slip',max(r['peak_tangent']for r in hits),max(abs(r['pressure_time']-.625)for r in hits),flush=True)
    apertures=[aperture_trial(1693+j,c,api)for c in (False,True)for j in range(16)]
    write('holes',apertures)
    print('holes',sum(a['geometry']=='separate' for a in apertures),flush=True)
    stacks=[stack(api,name,s,8,j,flag)for name in ['focus','alternate','single','overtake']
            for s in [.12,.01,.0001,.000001]for flag in (False,True)for j in [0,8,21,4523,67533,5741]]
    write('stacks',stacks)
    for c in (False,True):
        q=[z for z in stacks if z['chart']==c]
        print('chart',c,'separation',sum(z['margin']>0 for z in q),'error',max(z['dv']for z in q),flush=True)


if __name__=='__main__':
    a=algebra()
    print(a,flush=True)
    write('algebra',a)
    controls(engine.load())
