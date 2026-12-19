"""Only the sampled coordinates and measured quantities used in the replay."""
import numpy as np
import base64,json
from pathlib import Path
root=Path(__file__).resolve().parent
data=root/'data'
output={}
def code(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<f8').tobytes()).decode('ascii')
for name in ('impact','closing','return','intact','aperture','failure'):
    d=np.load(data/(name+'.npz'))
    x=d['x']@d['R'].T
    s=d['history']
    if name in ('closing','failure'):x=x[:,:,[0,2,1]]
    mesh=dict(n=len(x[0]),k=int(d['k']),m=len(x)-1,h=float(d['h']),f=d['t'].tolist(),p=code(x),
        uv=np.round(d['rest'][:,:2],5).tolist(),
        jump=np.r_[0.,s[:,3]].tolist(),
        calls=np.r_[0,s[:,5]].astype(int).tolist(),
        loss=np.r_[0.,s[:,2]].tolist(),energy=np.r_[s[0,0],s[:,1]].tolist())
    if name=='failure':
        p,q=x[38,[11,12]]
        a,b,c=x[38,[10,21,20]]
        t,r,w=np.linalg.solve(np.stack([q-p,a-b,a-c],axis=1),a-p)
        assert 0<t<1 and min(r,w,1-r-w)>0
        mesh['hit']=float(t)
    output[name]=mesh
for i,name in enumerate(('fixed','scaled')):
    d=np.load(data/f'stack-{i}.npz')
    x=np.stack([d['x'],d['y']])@d['R'].T
    output[name]=dict(n=len(x[0]),k=len(x[0])//8,m=100,h=.00125,f=d['f'].tolist(),p=code(x),
        uv=np.round(x[0,:,:2],5).tolist(),spacing=float(d['spacing']))
raw=json.dumps(output,separators=(',',':'),allow_nan=False)
(root.parent/'docs'/'traces.js').write_text('const recordings = '+raw+';\n')
