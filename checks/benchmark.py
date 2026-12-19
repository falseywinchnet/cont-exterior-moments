"""Cost of an entire step, including the mutable pressure field and the two smooth advances."""
from pathlib import Path
import os,sys,platform,json,subprocess,time,statistics,ctypes as C
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from shell import Shell
from geometry import square

COUNTER=C.CDLL(str(ROOT/'build'/'libcount.so')).process_instructions
COUNTER.restype=C.c_uint64
COUNTER.argtypes=[]
LABELS=['dense','pullback','trace','advected','symmetric','reduced','polarized']


def sample(n,case='strike'):
    a,t=square(n-1,n-1,2)
    b,q=square(n-1,n-1,0)
    rest=np.vstack((a,b))
    f=np.vstack([t,q+len(a)])
    m=Shell(rest,f,density=1.,shear=40.,bulk=40.,bend=.0005)
    x=rest.copy()
    z=.25*np.cos(.25*x[:,0])+.12*np.sin(.5*x[:,1])
    sign=np.repeat([-1.,1.],len(a))
    x[:,2]=z+.035*sign
    x[len(a):,:2]+=np.array([.23,.14])
    v=np.zeros_like(x)
    v[:,2]=-sign*2.
    if case=='separate':
        x[:,2]+=sign*.6
    elif case=='turbulent':
        # Unrelated prescribed material motions. The two rough sheets
        # interleave in height, and the input supplies no partner IDs.
        rng=np.random.default_rng(758301+n)
        x[:,2]+=.04*rng.uniform(-1.,1.,len(x))
        v+=rng.uniform(-1.3,1.3,v.shape)
    elif case!='strike':raise KeyError(case)
    return m,x,v


def parameters(n):
    k=2*n*n
    return engine.Capacity(k*340,k*72,k*242,k*132)


def library(i):
    if i==6:return engine.load()
    return engine.load(ROOT/'build'/('libstage%d.so'%i))


def measure(mode,api,mesh,x,v,pitch,cap,batches=5,passes=1):
    c=engine.config(pitch=pitch,h=.025,gap=.04,kind='support',chart=True)
    start0=COUNTER()
    begin=time.perf_counter_ns()
    op=engine.Plan(mesh.reference,mesh.mass,mesh.t,capacity=cap,api=api)
    work=time.perf_counter_ns()-begin
    start1=COUNTER()
    times=[];instructions=[]
    with op:
        op.run(x,v,c,True)
        for j in range(batches):
            it=COUNTER()
            tic=time.perf_counter_ns()
            for k in range(passes):y,w,r=op.run(x,v,c,True)
            dt=time.perf_counter_ns()-tic
            end=COUNTER()
            times.append(dt/(passes*1.e6))
            instructions.append(round((end-it)/passes) if end>it>0 else 0)
    return y,w,dict(mode=LABELS[mode],n=len(x),faces=len(mesh.t),pitch=pitch,setup_ms=work/1.e6,
             setup_instructions=start1-start0 if start0>0 else 0,passes=passes,
             ms=times,counts=instructions,median_ms=statistics.median(times),
             median_counts=statistics.median(instructions),**r.record())


def run(shape,modegroup,rep,case,pitch,batches):
    m,x,v=sample(shape,case)
    ops={k:library(k)for k in modegroup}
    cap=parameters(shape)
    offset=rep%len(modegroup)
    order=modegroup[offset:]+modegroup[:offset]
    results={}
    passes=1 if shape>=32 else (3 if shape==16 else 6)
    for k in order:
        results[k]=measure(k,ops[k],m,x,v,pitch,cap,batches=batches,passes=passes)
    records=[]
    for i in order:
        y,w,s=results[i]
        ref=modegroup[0]
        y0,w0,_=results[ref]
        s.update(case=case,trial=rep,baseline=LABELS[ref],dx=float(abs(y-y0).max()),dv=float(abs(w-w0).max()))
        if 3 in results:s['from_motion']=float(abs(w-results[3][1]).max())
        if 2 in results:s['from_trace']=float(abs(w-results[2][1]).max())
        records.append(s)
    return records


def cpu(chip):
    compiler=subprocess.check_output([os.environ.get('CXX','c++'),'--version'],text=True).splitlines()[0]
    return dict(chip=chip,compiler=compiler,os=platform.platform(),arch=platform.machine(),
        python=platform.python_version(),numpy=np.__version__)


def main():
    trial=dict(host=cpu(os.environ.get('CONT_CHIP','unspecified')),rows=[])
    for rep in range(7):
        for n in (8,16,32,64):
            rows=run(n,list(range(7)),rep,'strike',.18,5)
            print(rep,n,'strike',[(r['mode'],round(r['median_ms'],3)) for r in rows],flush=True)
            trial['rows'].extend(rows)
        for case in ('separate','turbulent'):
            trial['rows'].extend(run(32,[0,2,5,6],rep,case,.18,5))
        for n in (32,64):
            trial['rows'].extend(run(n,[0,5,6],rep,'strike',.25,5))
        (ROOT/'evidence'/'cost.json').write_text(json.dumps(trial,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':main()
