"""Legal visual-belief kinematic features. No world or teacher interface."""
import numpy as np
from research.flynav_v03.world import ACTIONS


def candidate_features(objects,control):
    objects=objects[objects[:,7]>.5]
    pos0=np.column_stack([objects[:,0]*5,-objects[:,1]*3])
    robot_motion=control[4:6]*[.7,1.2];pending=control[6:8]*[.7,1.2]
    velocity=np.column_stack([objects[:,2]+robot_motion[0],-objects[:,3]])
    goal=control[:2]*control[2]*5
    bearing=np.arctan2(goal[1],goal[0]);first=np.tile(np.arange(9),3);second=first.copy();second[9:18]=0
    second[18:]=1 if bearing>.2 else (2 if bearing<-.2 else 0)
    pos=np.zeros((27,2));heading=np.zeros(27);motion=np.tile(robot_motion,(27,1));clear=np.full(27,4.);clear1=clear.copy();reached=np.zeros(27,bool)
    dt=.1;initial=float(np.linalg.norm(goal));at1=np.zeros((27,2))
    for j in range(28):
        t=(j+1)*dt;actions=np.where(j*.1<.9,first,second);command=np.tile(pending,(27,1)) if j==0 else ACTIONS[actions]
        motion+=np.clip(command-motion,[-.15,-.3],[.15,.3]);motion[reached]=0;heading+=motion[:,1]*dt
        nxt=pos+motion[:,0,None]*dt*np.column_stack([np.cos(heading),np.sin(heading)])
        if len(objects):
            rel=(pos0+velocity*(t-dt))[None]-pos[:,None];change=(velocity*dt)[None]-(nxt-pos)[:,None]
            u=np.clip(-np.sum(rel*change,-1)/np.maximum(np.sum(change*change,-1),1e-10),0,1)
            # .25 m visual-size prior with robot .15 m; no per-world true radius.
            gap=np.linalg.norm(rel+u[...,None]*change,axis=-1)-.40
            # Retained tracks become less certain, not magically absent outside FOV.
            gap-=np.minimum(.08,.02*t*t)*(np.linalg.norm(velocity,axis=1)>.05)
            clear=np.where(~reached,np.minimum(clear,gap.min(1)),clear)
        pos=nxt;reached|=np.linalg.norm(pos-goal,axis=1)<.35
        if j==9:clear1=clear.copy();at1=pos.copy()
    distance=np.linalg.norm(pos-goal,axis=1);angle=np.arctan2(goal[1]-pos[:,1],goal[0]-pos[:,0])-heading
    result=np.column_stack([np.clip(clear,-1,3),np.maximum(.3-clear,0),clear<.04,np.clip(clear1,-1,3),
        (distance-initial)/3,(1-np.cos(angle)),ACTIONS[first,0],np.abs(ACTIONS[first,1]),ACTIONS[first,0]<=0,
        reached,at1[:,0]/2,at1[:,1]/2,np.cos(heading),np.sin(heading)])
    return result.astype(np.float32)
