"""Engineering action feasibility; preserves the existing physical guards."""
import math
from scoped_recovery import ScopedRecovery,wrap,corridor_distance,choose_corridor,recovery_velocity
from recovery_tracking import stable_target
POLICIES=('scoped_feasible','scoped_feasible_early','scoped_feasible_exit','scoped_feasible_early_exit')
def feasible_target(angles,ranges,heading,goal,target=None,side=0,elapsed=0.,last_switch=0.):
 minimum=min(ranges);front=corridor_distance(angles,ranges,0.,.19)
 if minimum<=.20:
  v,_=recovery_velocity(heading,heading,front,minimum,.14,translation_escape=True)
  return ((heading,side or -1) if v>0 else None),('straight_only' if v>0 else 'no_legal_motion'),front
 if target is None:
  selected,_=choose_corridor(angles,ranges,heading,goal,side,.19)
  return selected,'initial_feasible_turn',front
 return stable_target(angles,ranges,heading,goal,target,side,elapsed,last_switch,.19)
class FeasibleRecovery(ScopedRecovery):
 def reset(self):
  super().reset();self.brake_frames=0;self.braked=False;self.progress_samples=[];self.release_frames=0
 def begin(self,*args):
  super().begin(*args);self.brake_frames=0;self.braked=False;self.progress_samples=[];self.release_frames=0
 def step_progress(self,dt,position,goal_clear,distance,strict_exit):
  self.progress_samples.append((self.elapsed,float(distance)));self.progress_samples=[x for x in self.progress_samples if self.elapsed-x[0]<=1.05]
  sustained=(len(self.progress_samples)>1 and self.elapsed-self.progress_samples[0][0]>=.95 and self.progress_samples[0][1]-distance>=.08)
  self.release_frames=self.release_frames+1 if goal_clear and sustained else 0
  super().step(dt,position,False if strict_exit else goal_clear)
  if strict_exit and self.active and self.elapsed>=2 and self.displacement>=.5 and self.release_frames*dt>=.5:
   self.active=False;self.exit_reason='sustained_goal_progress'
 def brake(self,speed,error):
  if abs(error)<=math.radians(5):return False
  if self.braked:return False
  self.brake_frames=self.brake_frames+1 if abs(speed)<=.03 else 0
  self.braked=self.brake_frames>=2
  return not self.braked
