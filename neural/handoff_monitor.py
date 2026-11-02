"""Detect renewed cancellation after a recovery, without changing its actions."""
import math
from collections import deque

class HandoffMonitor:
    WINDOW = 2.0
    COOLDOWN = 2.0
    MIN_GAIN = .05
    MAX_EFFICIENCY = .25
    MIN_PATH = .15
    MIN_DIRECTION_PATH = .03
    MOVING_FRACTION = .60
    def __init__(self):self.reset()
    def reset(self):
        self.time=self.cooldown_until=0.;self.seen_recovery=False
        self.history=deque();self.triggers=0;self.stats={}
    def update(self,distance,speed,dt,position=None,recovery_active=False,detour_active=False):
        if not math.isfinite(float(dt)) or dt<=0:
            self.history.clear();self.stats={};return False
        self.time+=dt
        if detour_active:
            self.history.clear();self.stats={};return False
        if recovery_active:
            self.seen_recovery=True;self.history.clear();self.stats={};return False
        valid=(position is not None and len(position)==2 and dt>0 and all(math.isfinite(float(v)) for v in (*position,distance,speed,dt)))
        if not self.seen_recovery or not valid or self.time<self.cooldown_until:
            self.history.clear();self.stats={};return False
        self.history.append((self.time,float(distance),float(speed),float(dt),tuple(position)))
        while self.history and self.time-self.history[0][0]+self.history[0][3]>self.WINDOW+1e-8:self.history.popleft()
        a=list(self.history);elapsed=sum(x[3] for x in a)
        if elapsed<self.WINDOW-1e-8:return False
        path=sum(abs(x[2])*x[3] for x in a);moving=forward=reverse=0.;sign=switches=0
        for _,_,v,d,_ in a:
            z=1 if v>.03 else -1 if v<-.03 else 0
            if z:
                moving+=d;switches+=int(sign!=0 and sign!=z);sign=z
                if z>0:forward+=abs(v)*d
                else:reverse+=abs(v)*d
        gain=a[0][1]-a[-1][1];eff=math.dist(a[0][4],a[-1][4])/path if path else 0.
        failed=(path>=self.MIN_PATH and moving>=self.MOVING_FRACTION*elapsed and gain<self.MIN_GAIN and eff<=self.MAX_EFFICIENCY and switches>=1 and min(forward,reverse)>=self.MIN_DIRECTION_PATH)
        self.stats=dict(window_s=elapsed,gain=gain,path=path,efficiency=eff,switches=switches,forward_path=forward,reverse_path=reverse,cancellation=failed)
        if not failed:return False
        self.triggers+=1;self.cooldown_until=self.time+self.COOLDOWN;self.history.clear();return True
    def status(self):
        return dict(handoff_seen_recovery=self.seen_recovery,handoff_triggers=self.triggers,handoff_window=dict(self.stats))
