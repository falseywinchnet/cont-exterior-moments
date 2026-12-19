"""Build vector figures and numerical rows from the recorded evidence."""
from pathlib import Path
import json
from statistics import median
import numpy as np
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'show'/'data'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
INK=np.array([.065,.116,.169])
BLUE=np.array([.012,.338,.432])
TEAL=np.array([.022,.57,.56])
RUST=np.array([.80,.233,.115])
GOLD=np.array([.868,.556,.106])
WHITE=np.ones(3)
SOFT=np.array([.82,.857,.864])
GRAY=np.array([.297,.350,.387])


def make(name,height):
    global pdf
    pdf=canvas.Canvas(str(OUT/f'{name}.pdf'),pagesize=(248,height),invariant=1)
    pdf.setTitle(name)
    pdf.setCreator('CONT, recorded measurements')
    pdf.setLineCap(1)
    pdf.setLineJoin(1)


def label(x,y,text,size=7,color=INK,align='center',bold=False):
    pdf.setFillColorRGB(*color)
    pdf.setFont('Helvetica-Bold'if bold else 'Helvetica',size)
    {'center':pdf.drawCentredString,'left':pdf.drawString,'right':pdf.drawRightString}[align](x,y,text)


def stroke(color,width):
    pdf.setLineWidth(width)
    pdf.setStrokeColorRGB(*color)


def segments(pts,c=INK,width=.6,fill=None,closed=False):
    p=pdf.beginPath()
    p.moveTo(*pts[0])
    for q in pts[1:]:p.lineTo(*q)
    if closed:p.close()
    stroke(c,width)
    if fill is not None:pdf.setFillColorRGB(*fill)
    pdf.drawPath(p,fill=int(fill is not None),stroke=1)


def line(x,y,a,b,c=INK,w=.6):segments([(x,y),(a,b)],c,w)


def dot(x,y,c,r=1.45):
    pdf.setFillColorRGB(*c)
    pdf.circle(x,y,r,stroke=0,fill=1)


def unit(d):return d/np.linalg.norm(d)


def faces(p,f,axis,origin,scale,color):
    eye=unit(np.array(axis))
    a=unit(np.cross([0.,0.,1.],eye))
    b=np.cross(eye,a)
    proj=p@np.stack((a,b,eye),axis=1)
    pos=proj[:,:2]*scale+origin
    sun=unit([-.31,-.55,.88])
    for j in np.argsort(proj[f,2].mean(1)):
        ids=f[j]
        d,e,r=p[ids]
        normal=unit(np.cross(e-d,r-d))
        shade=.67+.23*abs(normal@sun)+.10*abs(eye@normal)
        c=color[j]*shade+(.95-shade)*WHITE*.18
        segments(pos[ids],c*.68+.22*INK,.24,c,True)
    return pos


def strip():
    data=np.load(DATA/'closing.npz')
    x=data['x']@data['R'].T
    t=data['t']
    frac=(t%11).mean(1)/10
    center=1.-abs(frac*2-1)
    color=BLUE+(TEAL-BLUE)*center[:,None]+.15*center[:,None]
    color[frac>.9]=RUST
    make('strip',104)
    for k,j in enumerate([0,17,34]):
        u=41+83*k
        # Rotate the model so its open axis points up in the projection.
        y=x[j][:,[0,2,1]]
        pos=faces(y,t,[.17,-1.,.57],(u,58),17.8,color)
        segments(pos[::11],INK,1.3)
        segments(pos[10::11],RUST,1.2)
        label(u,11,['Initial pose','Approach','First pulse'][k],7.6,INK,bold=True)
        label(u,2,f'Step {j}',6.4,GRAY)
    pdf.save()


def layers():
    make('layers',113)
    for k in range(2):
        data=np.load(DATA/('stack-%d.npz'%k))
        x=data['x'][:,2].reshape(8,-1).mean(1)
        y=data['y'][:,2].reshape(8,-1).mean(1)
        def py(z):return 25+9.25*(3.5+z/.01)
        x0=11+125*k;x1=x0+102.
        label(.5*(x0+x1),104,['Fixed spacing','Motion frame'][k],8.3,INK,bold=True)
        label(.5*(x0+x1),95,['Signed gap  -0.504','Signed gap  +0.504'][k],7,[RUST,BLUE][k])
        for j,(a,b) in enumerate(zip(x,y)):
            c=[RUST,BLUE][j] if j<2 else SOFT*.70
            line(x0,py(a),x1,py(b),c,1.45 if j<2 else .62)
            for X,Z in [(x0,a),(x1,b)]:dot(X,py(Z),c,1.65 if j<2 else 1.15)
        label(x0,11,'Start',6.6,GRAY,'left')
        label(x1,11,'End',6.6,GRAY,'right')
    line(124,9,124,109,SOFT,.5)
    pdf.save()


def opening():
    make('opening',117)
    for k,name in enumerate(['intact','aperture']):
        data=np.load(DATA/(name+'.npz'))
        x=data['x']@data['R'].T
        t=data['t'];K=int(data['k'])
        color=np.broadcast_to(BLUE,(len(t),3)).copy()
        color[t[:,0]>=K]=GOLD
        Y=77.-53.*k
        for j,s in enumerate([0,16,42]):
            faces(x[s],t,[.28,-1.,.19],(29+58*j,Y),11.,color)
        label(4,Y+20,['Intact','Cut'][k],7,INK,'left',True)
        z=x[:,K:,2].mean(1)
        line(180,Y,244,Y,SOFT,.7)
        line(180,Y-16,180,Y+16,GRAY,.45)
        trace=np.stack([np.linspace(180,244,len(z)),Y+34*z],1)
        segments(trace,GOLD,1.4)
        dot(244,trace[-1,1],RUST,1.6)
        label(244,Y+20,'Center height',6.7,GRAY,'right')
    for X,s in zip([29,87,145],[0,16,42]):label(X,108,f'Step {s}',7,INK,bold=True)
    line(2,50,246,50,SOFT,.4)
    pdf.save()


def failure():
    data=np.load(DATA/'failure.npz')
    x=data['x']@data['R'].T
    make('failure',121)
    for k,j in enumerate([37,38]):
        l=3+125*k
        pdf.saveState()
        clip=pdf.beginPath();clip.rect(l,12,117,87);pdf.clipPath(clip,stroke=0)
        A=x[j]
        def uv(p):return (p[...,:2]-[0.,-.19])*805.+[l+58.5,55.]
        a,b,c=A[[10,21,20]]
        p,q=A[[11,12]]
        segments(uv(A[[10,21,20]]),BLUE,1.2,.82*WHITE+.18*TEAL,True)
        segments(uv(A[[11,12]]),RUST,1.8)
        dot(*uv(p),RUST,2.35)
        if j==38:
            s,r,t=np.linalg.solve(np.stack([q-p,a-b,a-c],1),a-p)
            assert min(s,1-s,r,t,1-r-t)>0
            P=uv(p+s*(q-p))
            stroke(INK,.95);pdf.circle(*P,6.,fill=0,stroke=1)
            line(*P+[4.,5.],l+89,83,INK,.75)
            label(l+92,86,'Hit',7,INK,bold=True)
        else:
            line(*uv(p),l+31,36,GRAY,.7)
            label(l+22,28,'Vertex 11',6.7,GRAY)
        pdf.restoreState()
        stroke(SOFT,.55);pdf.rect(l,12,117,87,stroke=1,fill=0)
        label(l+58.5,109,f'Step {j}',8,INK,bold=True)
        label(l+58.5,2,['Before the crossing','Interior piercing'][k],6.8,[GRAY,RUST][k])
    pdf.save()


def tables():
    sets=json.loads((ROOT.parent/'evidence'/'stacks.json').read_text())
    lines=[]
    for name,h in [(r'$0.12$',.12),(r'$0.01$',.01),(r'$10^{-4}$',1.e-4),(r'$10^{-6}$',1.e-6)]:
        rows=[s for s in sets if s['spacing']==h]
        hits=[sum(s['margin']>0 for s in rows if s['chart']==flag)for flag in (False,True)]
        a,b=('%0.2e'%max(s['dv'] for s in rows if s['chart'])).split('e')
        err='$'+a+r'\times 10^{'+str(int(b))+'}$'
        lines.append(f'{name} & {hits[0]} & {hits[1]} & {err}'+r'\\')
    (ROOT/'stackrows.tex').write_text(r'\newcommand{\stacktab}{%'+'\n'+'\n'.join(lines)+'%\n}\n')
    data=json.loads((ROOT.parent/'evidence'/'cost.json').read_text())['rows']
    def rep(mode,n):
        return [r for r in data if r['mode']==mode and r['n']==n and r['pitch']==.18 and r['case']=='strike']
    labels={'dense':'Full field','pullback':'Point restriction','trace':'Line trace',
            'advected':'Tangent motion','symmetric':'Tangent, 21','reduced':'Tangent, 20',
            'polarized':'Polarized'}
    lines=[]
    for mode,title in labels.items():
        group=rep(mode,8192)
        t=[r['median_ms']for r in group]
        c=median(r['median_counts']for r in group)*1.e-6
        if mode=='polarized':lines.append(r'\midrule')
        lines.append(f'{title} & {median(t):.2f} & {min(t):.1f}--{max(t):.1f} & {c:.1f}'+r'\\')
    (ROOT/'costrows.tex').write_text(r'\newcommand{\costtab}{%'+'\n'+'\n'.join(lines)+'%\n}\n')
    make('cost',132)
    label(22,124,'Process instructions (millions, log scale)',7.5,INK,'left',True)
    def fy(c):return 21+33.*np.log10(c/5)
    for t in [10,50,200,1000,2500]:
        y=fy(t)
        line(24,y,244,y,SOFT,.5)
        label(20,y-2.3,f'{t:,}',6.2,GRAY,'right')
    for j,n in enumerate([128,512,2048,8192]):label(31+67*j,10,f'{n:,}',6.8,INK)
    label(130,1,'Material nodes',6.5,GRAY)
    for j,(mode,c)in enumerate([('dense',RUST),('polarized',BLUE),('reduced',GOLD)]):
        points=[]
        for k,n in enumerate([128,512,2048,8192]):
            a=median(r['median_counts']for r in rep(mode,n))*1.e-6
            points.append((31+67*k,fy(a)))
        if j==2:pdf.setDash([1.3,1.8])
        segments(points,c,1.2)
        pdf.setDash([])
        for x,y in points:dot(x,y,c,1.55 if j!=2 else 1.0)
        pos=[97,143,190][j]
        line(pos-8,27,pos,27,c,1.1)
        label(pos+2,24.9,labels[mode],6.1,c,'left')
    pdf.save()


if __name__=='__main__':
    strip();layers();opening();failure();tables()
