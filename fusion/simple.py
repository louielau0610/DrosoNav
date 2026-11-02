"""Explicit non-connectome engineering navigation baseline; identical public protection."""
import math
import numpy as np
from .core import Command
class SimplePolicy:
    def reset(self):pass
    def close(self):pass
    def command(self,ranges,angles,pose,goal):
        a=(angles+180)%360-180
        proximity=np.clip((1.5-np.asarray(ranges))/1.2,0,1)
        available=np.isfinite(proximity)
        left=float(np.max(proximity[(a>25)&(a<100)&available],initial=0.));right=float(np.max(proximity[(a<-25)&(a>-100)&available],initial=0.))
        relative=math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]
        return Command(.15,float(np.clip(1.2*math.sin(relative)+.8*(right-left),-1,1))),dict(source='engineered_simple',connectome_used=False)
