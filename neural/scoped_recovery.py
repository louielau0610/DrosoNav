"""Temporary lidar-selected heading; never writes the normal tangent side."""
import math

def wrap(angle):
    return (angle+math.pi)%(2*math.pi)-math.pi

def choose_heading(angles,ranges,heading,goal_bearing,normal_side=0.0):
    scores={}
    for side in [-1,1]:
        relative=wrap(goal_bearing+side*math.radians(70)-heading)
        values=[float(r) for a,r in zip(angles,ranges)
                if abs(wrap(float(a)-relative))<=math.radians(15) and math.isfinite(float(r)) and r>0]
        scores[side]=min(values) if values else 0.0
    if max(scores.values())<=0:return None,scores
    if abs(scores[1]-scores[-1])>.05:
        side=1 if scores[1]>scores[-1] else -1
    else:
        side=1 if normal_side>0 else -1
    return (wrap(goal_bearing+side*math.radians(70)),side),scores

class ScopedRecovery:
    DURATION=6.0
    def __init__(self):self.reset()
    def reset(self):
        self.active=False;self.elapsed=0.;self.target=None;self.side=0
        self.origin=None;self.displacement=0.;self.exit_reason='inactive'
        self.scores={-1:0.,1:0.}
    def begin(self,target,side,position,scores):
        self.active=True;self.elapsed=0.;self.target=float(target);self.side=int(side)
        self.origin=tuple(float(x) for x in position);self.displacement=0.
        self.scores=scores;self.exit_reason='active'
    def step(self,dt,position,goal_clear=False):
        if not self.active:return
        self.elapsed+=dt
        self.displacement=math.dist(self.origin,position)
        if self.elapsed>=2. and self.displacement>=.50 and goal_clear:
            self.active=False;self.exit_reason='goal_corridor_clear'
        elif self.elapsed+1e-9>=self.DURATION:
            self.active=False;self.exit_reason='duration_complete'
    def status(self):
        return dict(scoped_active=self.active,scoped_target=self.target,scoped_side=self.side,
                    scoped_elapsed_s=self.elapsed,scoped_displacement_m=self.displacement,
                    scoped_exit_reason=self.exit_reason,scoped_left_clearance=self.scores[1],
                    scoped_right_clearance=self.scores[-1])

HALF_WIDTH = .17  # wheel envelope ~.11 m plus .06 m clearance

def corridor_distance(angles,ranges,relative_heading,half_width=HALF_WIDTH):
    points=[]
    for angle,distance in zip(angles,ranges):
        if not math.isfinite(float(distance)) or distance<=0:return None
        a=wrap(float(angle)-relative_heading)
        x=float(distance)*math.cos(a);y=float(distance)*math.sin(a)
        if x>0 and abs(y)<half_width:points.append(x)
    return min(points) if points else None

def full_profile(scan,age):
    if scan is None or not math.isfinite(age) or not -.10<=age<=.4:return None
    if abs(scan.angle_increment)*(len(scan.ranges)-1)<2*math.pi-.1:return None
    ranges=[]
    for value in scan.ranges:
        value=float(value)
        if math.isnan(value) or value<=scan.range_min:return None
        ranges.append(scan.range_max if math.isinf(value) or value>scan.range_max else value)
    return [scan.angle_min+i*scan.angle_increment for i in range(len(ranges))],ranges

def choose_corridor(angles,ranges,heading,goal_bearing,side=0,half_width=HALF_WIDTH):
    preferred=1 if side>0 else -1
    scores={}
    for offset in [0]+[s*deg for deg in range(15,121,15) for s in [preferred,-preferred]]:
        target=wrap(goal_bearing+math.radians(offset))
        clearance=corridor_distance(angles,ranges,wrap(target-heading),half_width)
        if clearance is None:continue
        scores[offset]=clearance
        if clearance>=1.0:
            return (target,preferred if offset==0 else (1 if offset>0 else -1)),clearance
    if not scores:return None,0.
    offset=max(scores,key=lambda k:(scores[k],-abs(k)))
    clearance=scores[offset]
    if clearance<.30:return None,clearance
    return (wrap(goal_bearing+math.radians(offset)),preferred if offset==0 else (1 if offset>0 else -1)),clearance

def recovery_velocity(heading,target,forward_clearance,all_min,v_max,translation_escape=False):
    if translation_escape and abs(wrap(target-heading)) > math.radians(5):
        return 0.0,all_min>.20
    if translation_escape and .188 < all_min <= .20:
        # Certify a straight body corridor; close lateral points still forbid rotation.
        clear = (forward_clearance is not None and forward_clearance >= .30 and
                 abs(wrap(target-heading)) <= math.radians(5))
        return (min(.14,float(v_max)) if clear else 0.0),False
    if (forward_clearance is None or all_min<=.20 or
            abs(wrap(target-heading))>math.radians(15)):
        return 0.0,all_min>.20
    return (min(.14,float(v_max)) if forward_clearance>=.30 else 0.0),True
