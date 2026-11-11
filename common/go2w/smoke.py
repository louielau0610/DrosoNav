"""Short resource/interface check; not a research evaluation or hardware test."""
import json

import numpy as np

from common.go2w.base import Go2WBase
from common.go2w.sensory_interface import Proprioception
from common.go2w.target_adapter import BoundedTargetAdapter
from common.sp.control import Go2Plant


def main():
    base = Go2WBase()
    base.prepare(seed=0)
    start = float(base.data.time)
    sensor = Proprioception(seed=0)
    adapter = BoundedTargetAdapter()
    packet = None
    for _ in range(50):
        packet = sensor.sample(base)
        base.step([0., 0., 0.], target_adapter=adapter)
    state = base.measure()
    assert packet is not None and np.isfinite(packet['dq']).all()
    assert np.isfinite(base.data.qpos).all()
    assert state['height_m'] > .22 and state['tilt_rad'] < .5

    sp = Go2Plant()
    sp.reset()
    targets, _, _ = sp.low_level(np.tile([1., 0.], (4, 1)), 0., standing=True)
    sp.step(targets)
    assert np.isfinite(sp.data.qpos).all()
    print(json.dumps({
        'check': 'resource loading, zero adapter, causal sensor packet, short physics run',
        'go2w_total_simulated_seconds': float(base.data.time),
        'go2w_checked_seconds_after_initialization': float(base.data.time) - start,
        'sp_simulated_seconds': float(sp.data.time),
        'height_m': state['height_m'],
        'tilt_rad': state['tilt_rad'],
        'research_episodes': 0,
        'training': 0,
    }, indent=2))


if __name__ == '__main__':
    main()
