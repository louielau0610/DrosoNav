"""Separate waypoint acceptance from the neural controller's distant directional cue.
No engineered turn is added: the wrapped model still owns candidate v,w.
"""
import math
from .core import Command
class NavigationModel:
    def __init__(self,model,distance=1.):self.model=model;self.distance=distance;self.waypoint=None;self.virtual=None;self.frame=None
    def reset(self):self.model.reset();self.virtual=None
    def set_goal(self,goal):self.waypoint=tuple(goal);self.virtual=None
    def configure_limits(self,limits):
        if hasattr(self.model,'configure_limits'):self.model.configure_limits(limits)
    def observe(self,frame):
        self.frame=frame
        if hasattr(self.model,'observe'):self.model.observe(frame)
    def command(self,ranges,angles,pose,goal):
        if self.virtual is None:
            dx,dy=goal[0]-pose[0],goal[1]-pose[1];distance=math.hypot(dx,dy)
            scale=max(distance,self.distance)/max(distance,1e-9);self.virtual=(pose[0]+scale*dx,pose[1]+scale*dy)
            if hasattr(self.model,'set_goal'):self.model.set_goal(self.virtual)
        command,activity=self.model.command(ranges,angles,pose,self.virtual)
        return command,dict(activity,planner_waypoint=list(goal),neural_direction_goal=list(self.virtual),control_owner='wrapped_model',range_extension_m=self.distance)
    def close(self):self.model.close()
