from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.clipped import test


def measure(stem,limit=0):
    data=json.loads((ROOT/'evidence'/(stem+'folds.json')).read_text())
    entries=[]
    for r in data:
        if not r['monitor']:continue
        with np.load(ROOT/'build'/('strip-'+str(r['seed'])+'.npz'))as f:
            x,t=f['x'],f['f']
        for j in r['monitor']:
            outcome=[test(x[j-1],x[j],t,order=m)for m in [1,2,3]]
            entries.append(dict(case=r['case'],seed=r['seed'],step=j,proof=[
                int(sum(s['unresolved'])) if s['local'] else -1 for s in outcome]))
        if limit and len(entries)>limit:break
        if len(entries)%7==0:print(len(entries),np.sum(np.array([a['proof']for a in entries])==0,axis=0),flush=True)
    return entries


if __name__=='__main__':
    rows=measure('')+measure('confirmation-')
    p=np.array([r['proof']for r in rows])
    print(len(rows),(p==0).sum(0),p.sum(0))
    (ROOT/'evidence'/'stronger.json').write_text(json.dumps(rows,indent=1)+'\n')
