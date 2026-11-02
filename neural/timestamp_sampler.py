"""Timestamped 20Hz input frames; no changes to neural maps or safety sensors."""
import math
from bisect import bisect_right
class TimestampSampler:
 def __init__(self,dt=.05,delay=.05,scan_period=.2):
  if dt<=0 or delay<dt or scan_period<=0:raise ValueError('Invalid sample timing')
  self.dt=dt;self.delay=delay;self.scan_period=scan_period;self.scans={};self.odom={};self.last=None;self.fault=None
 def add_scan(self,stamp,msg):self.scans[float(stamp)]=msg;self._trim(self.scans,stamp)
 def add_odom(self,stamp,state):self.odom[float(stamp)]=tuple(state);self._trim(self.odom,stamp)
 def _trim(self,data,stamp):
  for k in list(data):
   if k<stamp-2.:del data[k]
 def choose(self,now):
  target=math.floor((now-self.delay+1e-8)/self.dt)*self.dt
  if self.last is not None and target<=self.last+1e-8:return None
  if self.last is not None and target-self.last>self.dt+1e-6:
   self.fault='clock_slot_skipped';return None
  sk=sorted(self.scans);ok=sorted(self.odom)
  si=bisect_right(sk,target+1e-8)-1;oi=bisect_right(ok,target+1e-8)-1
  expected=math.floor((target+1e-8)/self.scan_period)*self.scan_period
  if si<0 or oi<0 or sk[si]<expected-1e-6:return None
  lo=ok[oi]
  if abs(lo-target)<1e-8:hi=lo
  elif oi+1<len(ok):hi=ok[oi+1]
  else:return None
  if hi-lo>.06:return None
  a=self.odom[lo];b=self.odom[hi];f=0 if hi==lo else (target-lo)/(hi-lo)
  state=tuple(x+f*(y-x) for x,y in zip(a,b));yaw=a[2]+f*((b[2]-a[2]+math.pi)%(2*math.pi)-math.pi)
  state=(*state[:2],yaw,*state[3:]);self.last=target
  return dict(source_time=target,execution_time=now,execution_lag_s=now-target,scan_stamp=sk[si],odom_bracket=[lo,hi],state=state,scan=self.scans[sk[si]])
