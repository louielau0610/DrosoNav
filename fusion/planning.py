"""Explicit optional known-map planner; never implicitly enabled in neural evaluation."""
import hashlib, heapq, json, math
from pathlib import Path
import numpy as np

def load_mission(path, world_path):
    d=json.loads(Path(path).read_text())
    if d.get('schema')!=1 or d.get('frame_id')!='odom':
        raise ValueError('Mission requires schema=1 and frame_id=odom')
    if d.get('world_sha256')!=hashlib.sha256(Path(world_path).read_bytes()).hexdigest():
        raise ValueError('Mission/world hash mismatch')
    goals=np.asarray(d['goals'],float)
    if goals.ndim!=2 or goals.shape[1]!=2 or not len(goals) or not np.isfinite(goals).all():
        raise ValueError('Invalid mission goals')
    return goals

def astar(blocked,start,goal):
    """Inflated grid supplied explicitly by caller; diagonal corner cutting forbidden."""
    grid=np.asarray(blocked,bool)
    if grid.ndim!=2:raise ValueError('Expected 2D grid')
    def free(p):return 0<=p[0]<grid.shape[0] and 0<=p[1]<grid.shape[1] and not grid[p]
    if not free(start) or not free(goal):raise ValueError('Start/goal blocked or outside map')
    costs={start:0.}; parents={}; todo=[(0.,start)]
    while todo:
        _,p=heapq.heappop(todo)
        if p==goal:
            route=[p]
            while p in parents:p=parents[p];route.append(p)
            return route[::-1]
        for dx,dy in [(x,y) for x in [-1,0,1] for y in [-1,0,1] if x or y]:
            q=(p[0]+dx,p[1]+dy)
            if not free(q) or (dx and dy and (not free((p[0]+dx,p[1])) or not free((p[0],p[1]+dy)))):continue
            cost=costs[p]+math.hypot(dx,dy)
            if cost<costs.get(q,math.inf):
                costs[q]=cost;parents[q]=p;heapq.heappush(todo,(cost+math.dist(q,goal),q))
    raise ValueError('No route')
