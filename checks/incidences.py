"""Independent impulse solutions on all four normal grades."""
from pathlib import Path
import sys,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from geometry import basis


def generate(seed,grade,delta=.012,negative=False):
    rng=np.random.default_rng(seed)
    Q=basis(rng.normal(size=3))
    center=rng.uniform(-1.6,1.6,3)
    facets=np.empty((0,3),np.int64)
    segments=np.empty((0,2),np.int64)
    base=np.zeros((1,3))
    mix=[1.]
    direction=Q[2]
    left=1
    if grade=='p':
        second=base.copy()
        mix2=[1.]
    elif grade=='l':
        a=rng.uniform(.07,.93)
        if negative:a=-.3
        second=np.array([[-a,0.,0.],[1.-a,0.,0.]])
        segments=np.array([[1,2]])
        mix2=[1.-a,a]
    elif grade=='v':
        a=rng.dirichlet([2.,2.,2.])
        if negative:a=np.array([.5,.75,-.25])
        second=np.array([[0.,0.,0.],[1.37,0.,0.],[.37,.86,0.]])
        second-=a@second
        facets=np.array([[1,2,3]])
        mix2=a
    elif grade=='e':
        left=2
        a,b=rng.uniform(.07,.93,2)
        if negative:a=1.25
        mix=[1.-a,a];mix2=[1.-b,b]
        base=np.array([[0.,-a,0.],[0.,1.-a,0.]])
        second=np.array([[-b,-.33*b,0.],[1.-b,.33*(1.-b),0.]])
        segments=np.array([[0,1],[2,3]])
    else:raise KeyError(grade)
    contact=np.vstack((base,second))@Q+center
    contact[:left]+=direction*delta
    t=rng.uniform(.15,.85)
    speed=rng.uniform(.33,2.7)
    h=rng.uniform(.04,.38)/speed
    boost=rng.normal(size=3)
    v=boost+np.zeros_like(contact)
    tangent=rng.uniform(-.25,.25,2)@Q[:2]
    v[:left]+=speed*(tangent-direction)
    if grade=='p' and negative:v[:left]+=2.*direction*speed
    x=contact-h*t*v
    # For a negative PP control the two states are already separating.
    if grade=='p' and negative:x[:left]+=2*t*h*speed*direction
    g=np.r_[mix,-np.array(mix2)][:,None]*direction
    m=rng.uniform(.23,1.62,len(x))
    restitution=rng.choice([0.,.35,.8,1.])
    coefficient=(1+restitution)*speed/np.sum(g*g/m[:,None])
    dv=g*coefficient/m[:,None]
    if negative:dv*=0.
    data=dict(x=x,v=v,t=facets,m=m,h=h,e=restitution,segments=segments,
              pitch=rng.uniform(.18,.48),phase=rng.random(3),gap=delta,channels=grade)
    return data,dict(x=x+h*v+h*(1.-t)*dv,v=v+dv,time=t)


def trial(seed,kind,delta,negative=False,driver=engine.solve):
    data,expected=generate(seed,kind,delta,negative)
    result=driver(**data)
    return dict(seed=seed,kind=kind,gap=delta,negative=negative,
                drift=float(abs(result.x-expected['x']).max()),jump=float(abs(result.v-expected['v']).max()),
                timing=abs(result.time-expected['time']) if not negative else 0.,
                momentum=result.momentum,torque=result.angular,center=result.center,emits=result.coverage,
                gain=result.outgoing-result.incoming)
