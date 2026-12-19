"""Cell-supported interval tests. Only the final inequalities require exact arithmetic."""
import numpy as np
from checks.fieldproof import PAD,SCALE,AXES,cover,hulls,immersion,boundary,positive,pack,plus,covector


def numbering(*fields):
    table={}
    out=[]
    for f in fields:
        out.append(np.array([table.setdefault(s,len(table)) for s in f[2]],np.int64))
    return len(table),out


def moments(a,b,t,field,offset,extent):
    # Chord support relative to twice the integer cell center. Each
    # coordinate has absolute uncertainty at most 2 PAD in these units.
    _,who,keys=field
    q=hulls(a,b,t)
    m=q.shape[1]//2
    center=(2*np.array(keys)+1)*extent
    values=2*q[who]-center[:,None,:]
    mid=(q[:,:m]+q[:,m:]).astype(float)
    if m==3:axis=np.cross(mid[:,1]-mid[:,0],mid[:,2]-mid[:,0])
    elif m==2:axis=mid[:,1]-mid[:,0]
    else:axis=np.zeros((len(t),3))
    axis/=np.maximum(1.e-26,np.linalg.norm(axis,axis=1))[:,None]
    return values,axis[who],offset,t[who]


def eigen(data,count):
    q,n,keys,t=data
    m=np.zeros((count,3,3))
    np.add.at(m,keys,n[:,:,None]*n[:,None,:])
    eigen,vectors=np.linalg.eigh(m)
    if t.shape[1]==3:normal=vectors[:,:,2]
    else:normal=vectors[:,:,0]
    return covector(normal)


def project(data,axis,extent):
    X,n,keys,t=data
    d=axis[keys]
    power=(d*n).sum(1)
    val=n*power[:,None]
    if t.shape[1]==2:val=d-val
    if t.shape[1]==1:val=d
    v=np.clip(np.rint(val),-65536,65536).astype(np.int64)
    # h_{P cap cell}(d) <= h_P(v)+h_cell(d-v).
    # Minimize over the two stated decompositions.
    r=np.einsum('nij,nj->ni',X,d)
    u=np.einsum('nij,nj->ni',X,v)
    extra=2*PAD*abs(d).sum(1)
    margin=2*PAD*abs(v).sum(1)+extent*abs(d-v).sum(1)
    lo=np.maximum(r.min(1)-extra,u.min(1)-margin)
    hi=np.minimum(r.max(1)+extra,u.max(1)+margin)
    return lo,hi


def prove(source,query,extent,axes,edge,order=1):
    X,n,k,t=source
    A,B,H,U=query
    # Count the disjoint entries with scalar site and corner moments.
    count=np.bincount(k,minlength=len(axes[0]))
    val={}
    incidences=[tuple((s,int(v)) for v in row) for s,row in zip(k,t)]
    for row in incidences:
        for a in row:val[a]=val.get(a,0)+1
    need={}
    for j,(s,row) in enumerate(zip(H,U)):
        k0=tuple((s,int(v))for v in row)
        size=int(count[s])+int(edge)-sum(val.get(a,0)for a in k0)
        if size:need[j]=k0
    sequence=[len(need)]
    # This sparsification removes zero rows from the proof only.
    for axis in axes:
        if not need:break
        asked={H[j]for j in need}
        low,high=project(query,axis,extent)
        lo,hi=project(source,axis,extent)
        mass={};star={};empty=(0,)*9
        for i,s in enumerate(k):
            if s not in asked:continue
            w=pack(int(lo[i]),int(hi[i]))
            plus(mass.setdefault(s,[0]*9),w)
            for a in incidences[i]:plus(star.setdefault(a,[0]*9),w)
        bad={}
        for j,row in need.items():
            q=mass[H[j]].copy()
            for a in row:
                w=star.get(a,empty)
                for i in range(9):q[i]-=w[i]
            if edge:plus(q,pack(int(lo[j]),int(hi[j])))
            if not positive(int(low[j]),int(high[j]),q):bad[j]=row
        if order>1 and bad:
            bad=stronger(order,bad,k,incidences,H,lo,hi,low,high,edge)
        need=bad
        sequence.append(len(need))
    return len(need),sequence


def stronger(order,bad,k,incidences,H,lo,hi,low,high,edge):
    from checks.polynomial import lift,test
    requested={H[j] for j in bad}
    width=(2*order+1)**2
    mass={};star={};empty=(0,)*width
    for i,s in enumerate(k):
        if s not in requested:continue
        w=lift(int(lo[i]),int(hi[i]),order)
        for val in [mass.setdefault(s,[0]*width)]+[star.setdefault(a,[0]*width) for a in incidences[i]]:
            for m in range(width):val[m]+=w[m]
    left={}
    for j,row in bad.items():
        v=mass[H[j]].copy()
        for a in row:
            w=star.get(a,empty)
            for i in range(width):v[i]-=w[i]
        if edge:
            z=lift(int(lo[j]),int(hi[j]),order)
            for i in range(width):v[i]+=z[i]
        if not test(int(low[j]),int(high[j]),v,order):left[j]=row
    return left


def test(x,y,t,pitch=.3,phase=(.129,.416,.723),extra=3,order=1):
    if x.shape!=y.shape or x.shape[1]!=3 or not 2.**-10<=pitch<=4.:raise ValueError('invalid geometry')
    if not np.isfinite([x,y]).all() or np.max(np.abs([x,y]))>32:raise ValueError('proof domain')
    if np.any(abs(np.asarray(phase))>1):raise ValueError('invalid shift')
    extent=int(np.rint(pitch*SCALE))
    offset=np.rint(extent*np.array(phase)).astype(np.int64)
    a,b=(np.rint(z*SCALE).astype(np.int64)+offset for z in (x,y))
    edges,_=boundary(t)
    p=np.arange(len(x))[:,None]
    V,E,F=[hulls(a,b,i) for i in (p,edges,t)]
    if not immersion(F):return dict(ok=False,local=False)
    A,B,C=[cover(q,i,extent) for q,i in ((V,p),(E,edges),(F,t))]
    count,index=numbering(A,B,C)
    P,L,T=[moments(a,b,q,f,k,extent) for q,f,k in zip((p,edges,t),(A,B,C),index)]
    normals=[eigen(T,count),eigen(L,count)]
    for axis in AXES[:extra]:
        normals.append(np.broadcast_to(8192*axis,(count,3)))
    pf,first=prove(T,P,extent,normals,False,order)
    ee,second=prove(L,L,extent,normals,True,order)
    return dict(ok=(pf+ee==0),local=True,emissions=[len(r[1])for r in (A,B,C)],
                unresolved=(pf,ee),face=first,line=second)
