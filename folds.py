"""Isometric strip configurations with no weld or contact data."""
import numpy as np
from geometry import square


def book(arm=6,rows=4,speed=1.,slant=0.):
    # Two arms of a single uncut strip separated by a unit vertical band.
    # At this instant both arms rotate about their own material root.
    m=2*arm+1
    y,t=square(m,rows-1,split=2)
    a=np.abs(y[:,0])-.5
    side=np.sign(y[:,0])
    x=np.column_stack((a,y[:,1],.5*side))
    v=np.zeros_like(x)
    v[:,2]=-speed*side*(a/arm)*(1.+slant*y[:,1]/rows)
    return y,t,x-x.mean(0),v


def coil(steps=10,rows=3,opening=1.6,speed=1.,offset=0.):
    y,t=square(steps,rows-1,split=2)
    phase=2*np.pi/(steps+opening)
    r=.5/np.sin(.5*phase)
    dr=-.5*r/np.tan(.5*phase)
    s=y[:,0]
    roll=s*phase
    a,b=np.sin(roll),np.cos(roll)
    x=np.column_stack((r*a,y[:,1],r*b+offset*2*s/steps))
    v=np.column_stack((dr*a+r*s*b,np.zeros_like(a),dr*b-r*s*a))
    v*=speed/np.max(np.abs(v[:,0]))
    return y,t,x-x.mean(0),v-v.mean(0)
