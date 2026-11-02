"""Offline mission validation and optional grid routing. No command output."""
import argparse,json
import numpy as np
from .planning import load_mission,astar

def main():
    p=argparse.ArgumentParser();p.add_argument('--mission',required=True);p.add_argument('--world',required=True)
    p.add_argument('--inflated-grid',required=True,help='Boolean NPY: obstacles already inflated by configured robot radius and margin')
    p.add_argument('--resolution',type=float,required=True);p.add_argument('--origin',type=float,nargs=2,required=True);p.add_argument('--start',type=float,nargs=2,required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    if not np.isfinite([a.resolution,*a.origin,*a.start]).all() or a.resolution<=0:raise ValueError('Invalid map coordinates')
    goals=load_mission(a.mission,a.world);grid=np.load(a.inflated_grid,allow_pickle=False)
    if grid.dtype!=np.bool_:raise ValueError('Expected explicit boolean inflated grid')
    def cell(xy):return tuple(np.floor((np.asarray(xy)-a.origin)/a.resolution).astype(int)[::-1])
    here=cell(a.start);routes=[]
    for goal in goals:
        target=cell(goal);routes.append(astar(grid,here,target));here=target
    with open(a.output,'x') as f:json.dump(dict(frame_id='odom',routes_row_col=routes,scope='offline known-map planning; no live control'),f,indent=2)
if __name__=='__main__':main()
