"""Time resolution study across both original self-contact blocks.

The time horizon, pitch, gap, mass, boundary and input velocity stay fixed.
The five original failures were checked first. Here every member, including
the previously separated motions, is run at both finer resolutions. These
results measure sensitivity on existing inputs, not independent validation.
"""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import engine
from checks.loops import simulate
from checks.frozen import write


def main():
    api=engine.load()
    originals=[]
    for name in ('folds','confirmation-folds'):
        with (ROOT/'evidence'/(name+'.json')).open() as stream:
            originals.extend(json.load(stream))
    results=[]
    for s in originals:
        for ratio in (2,4):
            z=simulate(s['case'],s['stagger'],s['slant'],s['seed'],
                n=s['n']*ratio,h=s['h']/ratio,engine=engine.NativeFlow,kind='support',pitch=.18,
                gap=.04,chart=True,capacity=engine.Capacity(360000,55000,120000,70000),api=api)
            print(s['seed'],ratio,z['geometry'],z['energy'],flush=True)
            z['base']=s['geometry']
            results.append(z)
        write('refine',results)


if __name__=='__main__':
    main()
