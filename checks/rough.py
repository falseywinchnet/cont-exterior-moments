"""Positive-gap rough strikes and a separate control with initial intersections."""
from checks.benchmark import *
from checks.geometry import exact_piercing


def errors(api0,api1,mesh,x,v,pitch=.18,h=.025,kind='support'):
    cap=parameters(32)
    cfg=engine.config(pitch=pitch,gap=.04,h=h,kind=kind,chart=True)
    a=[]
    for api in (api0,api1):
        with engine.Plan(mesh.reference,mesh.mass,mesh.t,capacity=cap,api=api) as p:
            y,w,r=p.run(x,v,cfg,True)
            a.append((y,w,r))
    y,w,e=a[0];u,b,r=a[1]
    I=abs(b-w)
    return dict(rms=float(np.sqrt(np.mean(I*I))),maximum=float(np.max(I)),
      p99=float(np.quantile(I,.99)),p999=float(np.quantile(I,.999)),motion=float(abs(y-u).max()),
      rows=[e.rows,r.rows],intensity=[e.initial,e.final,r.final],exceed=int(np.sum((I>.1).any(1))))


def create(seed,opening=.14,sigma=.04):
    # The two triangulations are independent. Both sample the same height
    # function on offset grids. Strict clearance follows from its Hessian.
    m,x,v=sample(32)
    rng=np.random.default_rng(seed)
    side=np.repeat([-1.,1.],len(x)//2)
    x[:,2]=.25*np.cos(.25*x[:,0])+.12*np.sin(.5*x[:,1])+.5*opening*side
    x[:,2]+=sigma*rng.uniform(-1.,1.,len(x))
    v+=rng.uniform(-1.3,1.3,v.shape)
    return m,x,v


def assess(method,n=12):
    target=library(method)
    direct=library(0)
    m,x,v=sample(32,'turbulent')
    assert exact_piercing(*x[[1031,1032]],*x[[7,8,39]])
    rows=[dict(id='overlap',kind=k,**errors(direct,target,m,x,v,kind=k))for k in ['cov','support']]
    for seed in range(25377,25377+n):
        mesh,p,u=create(seed)
        for k in ['support','cov']:
            rows.append(dict(id=seed,kind=k,**errors(direct,target,mesh,p,u,kind=k)))
    return rows


if __name__=='__main__':
    rows=[]
    for stage in (2,5,6):
        rows.extend(dict(stage=stage,**a)for a in assess(stage))
    (ROOT/'evidence'/'rough.json').write_text(json.dumps(rows,indent=1)+'\n')
    for k in ['support','cov']:
        a=[r for r in rows if r['kind']==k and r['id']!='overlap' and r['stage']==6]
        for c in ('rms','maximum','p99','p999','motion','exceed'):
            print(k,c,np.median([s[c]for s in a]),max(s[c]for s in a))
