"""Boundary of the material two-chain. No world positions appear here."""
import numpy as np


def boundary(t):
    signed={}
    count={}
    for a,b,c in t:
        for i,j in ((a,b),(b,c),(c,a)):
            if i==j:raise ValueError('collapsed reference edge')
            code=(min(i,j),max(i,j))
            count[code]=count.get(code,0)+1
            if count[code]>2:raise ValueError("nonmanifold edge")
            signed[code]=signed.get(code,0)+(1 if i<j else -1)
    if any(abs(w)>1 for w in signed.values()):raise ValueError('inconsistent orientation')
    rim=[pair for pair,w in signed.items() if w]
    return np.array(list(signed),dtype=np.int64).reshape(-1,2),np.array(rim,dtype=np.int64).reshape(-1,2)
