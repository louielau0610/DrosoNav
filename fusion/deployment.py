"""Deployment calibration contract. Validates geometry; grants no hardware authority."""
from pathlib import Path
import json,hashlib,math

def validate(path,asset=None):
    d=json.loads(Path(path).read_text())
    required=['schema','kind','asset_sha256','base_frame','scan_frame','scan_xyz_m','scan_yaw_rad','body_radius_m','max_v_mps','braking_mps2','latency_s','margin_m']
    if set(d)!=set(required) or d['schema']!=1 or d['kind'] not in ('simulation','hardware'):raise ValueError('Invalid calibration schema')
    values=[*d['scan_xyz_m'],d['scan_yaw_rad'],d['body_radius_m'],d['max_v_mps'],d['braking_mps2'],d['latency_s'],d['margin_m']]
    if len(d['scan_xyz_m'])!=3 or not all(math.isfinite(x) for x in values) or min(d['body_radius_m'],d['braking_mps2'],d['max_v_mps'])<=0 or min(d['latency_s'],d['margin_m'])<0:raise ValueError('Invalid geometry/braking calibration')
    if asset and hashlib.sha256(Path(asset).read_bytes()).hexdigest()!=d['asset_sha256']:raise ValueError('Vehicle asset identity mismatch')
    stop=d['body_radius_m']+math.hypot(*d['scan_xyz_m'][:2])+d['max_v_mps']*d['latency_s']+d['max_v_mps']**2/(2*d['braking_mps2'])+d['margin_m']
    return dict(calibration=d,conservative_stop_distance_m=stop,hardware_authority=False)
