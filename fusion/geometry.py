"""Conservative SDF geometry and explicit static scan-mount verification."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import numpy as np

def inspect_model(path):
    root=ET.parse(path).getroot();model=root.find('model')
    if model is None:raise ValueError('Expected a single SDF model')
    def pose(element):
        p=element.find('pose')
        if p is not None and p.get('relative_to'):raise ValueError('Relative SDF poses require a resolved transform tree')
        return [float(x) for x in p.text.split()] if p is not None else [0.]*6
    links={};radius=0.
    for link in model.findall('link'):
        lp=pose(link);links[link.get('name')]=lp
        roll,pitch,yaw=lp[3:];cr,sr=math.cos(roll),math.sin(roll);cp0,sp0=math.cos(pitch),math.sin(pitch);cy,sy=math.cos(yaw),math.sin(yaw)
        R=np.array([[cy*cp0,cy*sp0*sr-sy*cr,cy*sp0*cr+sy*sr],[sy*cp0,sy*sp0*sr+cy*cr,sy*sp0*cr-cy*sr],[-sp0,cp0*sr,cp0*cr]])
        for collision in link.findall('collision'):
            cp=pose(collision);g=collision.find('geometry');xyz=np.asarray(lp[:3])+R@np.asarray(cp[:3]);centre=math.hypot(xyz[0],xyz[1]);box=g.find('box/size');cyl=g.find('cylinder');sphere=g.find('sphere/radius')
            if box is not None:bound=math.sqrt(sum(float(x)**2 for x in box.text.split()))/2
            elif cyl is not None:bound=math.hypot(float(cyl.findtext('radius')),float(cyl.findtext('length'))/2)
            elif sphere is not None:bound=float(sphere.text)
            else:raise ValueError('Unsupported collision geometry')
            radius=max(radius,centre+bound)
    return dict(collision_radius_bound_m=radius,links=links)

def verify_calibration(calibration,path):
    model=inspect_model(path);mount=model['links'].get(calibration['scan_frame'])
    if mount is None:raise ValueError('Scan frame missing in vehicle model')
    if any(abs(a-b)>1e-6 for a,b in zip(mount[:3],calibration['scan_xyz_m'])) or abs(mount[5]-calibration['scan_yaw_rad'])>1e-6:raise ValueError('Scan extrinsic mismatch')
    if calibration['body_radius_m']+1e-6<model['collision_radius_bound_m']:raise ValueError('Body radius does not bound collision geometry')
    return model
