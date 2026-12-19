"""Render three orthographic views and the y=0 sections of the saved panel flight.
The z buffer here is solely for illustration, after the physics and its audit.
"""
from pathlib import Path
import numpy as np
import zlib,struct

root=Path(__file__).resolve().parent
traces=np.load(root/'data'/'impact.npz')
x=traces['x']
t=traces['t'].astype(int)
m=int(traces['k'])
out=root.parent/'docs'
size=4
nx,ny=340*size,158*size
angle,elev=.41,.334
sx,cx=np.sin(angle),np.cos(angle)
st,ct=np.sin(elev),np.cos(elev)
axes=np.array([[cx,-sx,0],[sx*st,cx*st,ct],[-sx*ct,-cx*ct,st]])
light=np.array([-.38,-.50,.778])
ink=np.array([[16.,59.,91.],[118.,47.,19.]])
pigment=np.array([[60.,131.,174.],[207.,99.,40.]])
pale=np.array([[160.,210.,230.],[255.,200.,127.]])
mid=np.array([.17,.07,0.])
zoom=29.3*size

def png(file,rgb):
    def chunk(kind,raw):
        return struct.pack('>I',len(raw))+kind+raw+struct.pack('>I',zlib.crc32(kind+raw))
    y,x=rgb.shape[:2]
    header=struct.pack('>IIBBBBB',x,y,8,2,0,0,0)
    raster=b''.join(b'\x00'+row.tobytes()for row in rgb)
    file.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+chunk(b'IDAT',zlib.compress(raster,9))+chunk(b'IEND',b''))

def draw(index):
    p=x[index]
    pos=(p-mid)@axes.T
    scene=pos*zoom
    scene[:,0]+=nx/2;scene[:,1]=ny/2-scene[:,1]
    Z=np.full((ny,nx),-np.inf)
    image=np.full((ny,nx,3),255,dtype=np.uint8)
    for face in t:
        a,b,c=scene[face]
        e,g=b-a,c-a
        norm=np.cross(p[face[1]]-p[face[0]],p[face[2]]-p[face[0]])
        norm/=np.linalg.norm(norm)
        if norm@axes[2]<0:norm=-norm
        kind=int(face[0]>=m)
        center=p[face].mean(axis=0)
        ambient=.4+.6*max(0.,float(norm@light))
        gloss=abs(norm@np.array([.0,-.6,.8]))**7
        k=np.clip(ambient*.41+gloss*.19-.03*center[0]+.017*center[1]-.21,0.,.93)
        color=(1.-k)*pigment[kind]+k*pale[kind]
        color=color*(.47+.53*ambient)
        if kind==0:color*=.88
        det=e[0]*g[1]-e[1]*g[0]
        if abs(det)<.001:continue
        left,minY,_=np.maximum(np.floor(scene[face].min(0)).astype(int),0)
        right,maxY,_=np.minimum(np.ceil(scene[face].max(0)).astype(int),[nx,ny,0])
        Y,X=np.mgrid[minY:maxY,left:right]
        i,j=X+.5-a[0],Y+.5-a[1]
        u=(i*g[1]-j*g[0])/det;v=(e[0]*j-e[1]*i)/det
        z=a[2]+u*e[2]+v*g[2]
        keep=(u>=0)&(v>=0)&(1.-u-v>=0)&(z>Z[Y,X])
        X,Y,u,v=X[keep],Y[keep],u[keep],v[keep]
        Z[Y,X]=z[keep]
        signed=np.stack((1.-u-v,u,v),1)
        lengths=np.linalg.norm(np.stack([g-e,g,e])[:,:2],axis=1)
        dist=(signed*abs(det)/lengths).min(axis=1)/size
        # A constant physical response and camera scale across all views.
        # Albedo carries a muted directional variation for surface relief.
        edge=np.clip(1.-dist/.48,0.,1.)[:,None]
        glint=np.clip(1.-abs(dist-.62)/.45,0.,1.)[:,None]
        body=color[None,:]+glint*14.
        image[Y,X]=np.clip((1.-.73*edge)*body+.73*edge*ink[kind],0.,255.).astype(np.uint8)
    pixels=np.argwhere((image<245).any(-1))
    assert (pixels.min(0)>0).all()and(pixels.max(0)<[ny-1,nx-1]).all()
    png(out/f'panel-{index}.png',image)
    line=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 58" fill="none">',
          '<path d="M18 29H322" stroke="#bac2ca" stroke-width=".8" stroke-dasharray="2.5 3.5"/>']
    for f in t:
        z=p[f]
        pts=[]
        for j in range(3):
            a,b=z[j],z[(j+1)%3]
            if (a[1]<=0<b[1])or(b[1]<=0<a[1]):pts.append(a-a[1]*(b-a)/(b[1]-a[1]))
        if len(pts)!=2:continue
        color='#1d5c88'if f[0]<m else '#c45b21'
        u,v=pts
        line.append(f'<path d="M{170+30*(u[0]-.17):.3f} {29-20*u[2]:.3f}L{170+30*(v[0]-.17):.3f} {29-20*v[2]:.3f}" stroke="{color}" stroke-width="1.55" stroke-linecap="round"/>')
    (out/f'section-{index}.svg').write_text('\n'.join(line+['</svg>'])+'\n')

for index in [0,44,96]:draw(index)
