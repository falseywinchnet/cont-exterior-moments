"""Offline separating planes for complete drifts between recorded poses.

Every candidate normal is rounded to an integer and accepted only by
a separate integer inequality. Failure to propose a plane is inconclusive.
This reference may enumerate pairs. It is never linked into an advance.
"""
import numpy as np


def disjoint_supports(n,faces):
    # For shared vertices, allocate each of them to one side in all ways.
    # After cancellation every possible nonzero difference is covered.
    touched=np.bincount(faces.ravel(),minlength=n)
    sets=[set(map(int,t)) for t in faces]+[{int(i)} for i in np.flatnonzero(touched==0)]
    left=[]; right=[]
    def as_three(a):
        z=list(a)
        return z+[z[0]]*(3-len(z))
    for i,a in enumerate(sets):
        for b in sets[i:]:
            common=list(a&b)
            for k in range(1<<len(common)):
                u=a-b
                v=b-a
                for j,val in enumerate(common):
                    (u if (k>>j)&1 else v).add(val)
                if not u or not v:continue
                if a==b and min(a) not in u:continue
                left.append(as_three(u))
                right.append(as_three(v))
    return np.asarray(left),np.asarray(right)


def audit(xyz,faces):
    """Subtract two units here to allow extra dyadic chord rounding."""
    scale=2**17
    if np.max(abs(xyz))>32 or not np.isfinite(xyz).all():
        raise ValueError("outside dyadic proof domain")
    z=np.rint(scale*xyz).astype(np.int64)
    left,right=disjoint_supports(xyz.shape[1],faces)
    minimum=float('inf')
    count=0;attempts=0;fallback=0
    def solve(t,u,items):
        nonlocal minimum,count,attempts,fallback
        # A fixed normal that strictly separates both endpoints separates
        # every affine combination, including the entire drift in between.
        a=z[t,left[items]]
        b=z[t,right[items]]
        c=z[u,left[items]]
        d=z[u,right[items]]
        # Six projected vertices per side suffice. A plane that separates
        # the swept hulls also separates at equal times.
        a=np.concatenate((a,c),axis=1)
        b=np.concatenate((b,d),axis=1)
        direction=a.mean(1)-b.mean(1)
        for trial in range(48):
            peak=np.maximum(1.,abs(direction).max(axis=1))
            r=np.rint((2**18/peak)[:,None]*direction).astype(np.int64)
            if np.max(abs(r))>2**18:raise AssertionError("plane exceeds integer domain")
            # Use only integer arithmetic to establish a positive margin.
            pa=np.einsum('ijk,ik->ij',a,r)
            pb=np.einsum('ijk,ik->ij',b,r)
            length=abs(r).sum(1)
            margin=pa.min(1)-pb.max(1)-2*length
            good=margin>0
            if good.any():
                minimum=min(minimum,float((margin[good]/(length[good]*scale)).min()))
            attempts+=len(r)
            if good.all():return
            bad=~good
            # Frank-Wolfe iterations only suggest normals to test.
            index=np.arange(len(r))
            nextval=(a[index,pa.argmin(1)]-b[index,pb.argmax(1)])[bad]
            direction=direction[bad]
            step=nextval-direction
            den=np.einsum('ij,ij->i',step,step)
            tau=np.clip(-np.einsum('ij,ij->i',direction,step)/np.maximum(den,1.),0,1)
            direction+=tau[:,None]*step
            items=items[bad]
            a=a[bad];b=b[bad]
        fallback+=len(items)
        # For the rare difficult cases enumerate the closest face of
        # the Minkowski hull. Normalize trial normals in floating point.
        for A,B in zip(a,b):
            dif=(A[:,None]-B[None,:]).reshape(-1,3)
            candidates=[dif.astype(float)]
            p=dif.astype(float)
            i,j=np.triu_indices(len(p),1)
            delta=p[j]-p[i]
            q=-np.einsum('ij,ij->i',p[i],delta)
            den=np.einsum('ij,ij->i',delta,delta)
            candidates.append(p[i]+(q/np.maximum(den,1.))[:,None]*delta)
            # Cross two swept support edges or take one hull face normal.
            def sides(m):
                i,j=np.triu_indices(len(m),1)
                return (m[j]-m[i]).astype(float)
            ta,tb=sides(A),sides(B)
            both=np.vstack((ta,tb))
            ia,ib=np.triu_indices(len(both),1)
            cross=np.cross(both[ia],both[ib])
            candidates.extend((cross,-cross))
            r=np.vstack(candidates)
            r=np.rint((2**18/np.maximum(1.,abs(r).max(1)))[:,None]*r).astype(np.int64)
            if np.max(abs(r))>2**18:raise AssertionError("plane exceeds integer domain")
            length=abs(r).sum(axis=1)
            gap=(r@A.T).min(1)-(r@B.T).max(1)-2*length
            ok=gap>0
            if not ok.any():
                count+=1
            else:minimum=min(minimum,float((gap[ok]/(length[ok]*scale)).max()))
    all_ids=np.arange(len(left))
    for step in range(len(z)-1):solve(step,step+1,all_ids)
    return dict(denominator=scale,normalscale=2**18,disjoint=len(left),tests=len(left)*(len(z)-1),
                proposals=attempts,fallback=fallback,unknown=count,gap=minimum if not count else 0.)
