"""Independent process command lease. Monotonic deadlines are local-host only."""
from dataclasses import dataclass
import math
from .core import Command
@dataclass(frozen=True)
class Envelope:
    session: str
    sequence: int
    frame_stamp: float
    valid_until: float
    v: float
    w: float
    goal_key: str
class Gate:
    def __init__(self,timeout=.15):
        self.timeout=timeout;self.envelope=None;self.received=0.;self.session=None;self.sequence=-1;self.goal_key=None;self.after=-math.inf;self.reason='no_command'
    def change_goal(self,key,stamp):
        self.goal_key=key;self.after=stamp;self.envelope=None;self.reason='goal_changed';self.session=None;self.sequence=-1
    def receive(self,e,now):
        if not all(math.isfinite(x) for x in [e.frame_stamp,e.valid_until,e.v,e.w,now]):return False
        if e.v<-.12-1e-9 or e.v>.15+1e-9 or abs(e.w)>1.+1e-9:return False
        if self.goal_key is None or e.goal_key!=self.goal_key or e.frame_stamp<self.after:return False
        if e.valid_until<=now or e.valid_until-now>.3+1e-6:return False
        if self.session is not None and e.session!=self.session:
            # A process restart needs a new explicit goal, not an implicit takeover.
            self.envelope=None;self.reason='session_changed';return False
        if e.sequence<=self.sequence:return False
        self.session=e.session;self.sequence=e.sequence;self.envelope=e;self.received=now;return True
    def output(self,now,ros_now):
        e=self.envelope
        if e is None:return Command()
        if now-self.received>self.timeout or now>=e.valid_until or not 0<=ros_now-e.frame_stamp<=.3:
            self.reason='lease_expired';return Command()
        self.reason='lease_valid';return Command(e.v,e.w)
