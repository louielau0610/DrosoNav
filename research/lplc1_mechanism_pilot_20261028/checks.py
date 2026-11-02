"""Only mechanism-relevant development checks; no external test suite."""
import math
import numpy as np
from environment import advance, observe, actual_clearance, segment_distance, wrap
from observations import update
from controllers import GAINS, raw_response
from planner import select


def run_checks(parameters):
    checks = {}
    robot = np.array([1., 0., 0., 1., 0.])
    background = np.array([4., 1., 0., 0., .2, 2., .03, 0., 1.])
    first = observe(robot, background, np.zeros(3), 0)
    later = observe(advance(robot, 1., 0.), background, np.zeros(3), .05)
    angular_velocity = wrap(later[1]-first[1])/.05
    checks["stationary_object_forward_flow_not_regressive"] = angular_velocity > 0
    checks["crossing_tunnelling_detected"] = segment_distance(-1., 0., 1., 0.) == 0.
    nxt = advance(robot, -5., 5.)
    checks["actuator_limits"] = (abs(nxt[3]-.925) < 1e-12 and abs(nxt[4]-.15) < 1e-12)
    state = np.zeros(16); state[5:8] = -1.; state[10] = -1.
    hist = np.zeros((11, 3)); hist[:, 0] = -1.
    front = np.array([4., 0., -.8, 0., .25, 2., .03, 0., 1.])
    for k in range(5):
        sample = observe(robot, front, np.zeros(3), k*.05)
        phi, _, q, looming, beta = update(sample, robot, k*.05, .03, state, hist, parameters)
    checks["head_on_uses_shared_expansion"] = phi[5] > 0 and phi[1] == 0
    sample_scene = np.array([5., 1.2, -.3, -.6, .25, 2., .03, 0., 1.])
    mirrored = sample_scene.copy(); mirrored[[1, 3, 8]] *= -1
    noise = np.array([.8, -.2, .4])
    a, b = observe(robot, sample_scene, noise, 0), observe(robot, mirrored, noise, 0)
    checks["mirrored_sensor_stream"] = (abs(a[1]+b[1]) < 1e-12 and np.allclose(a[2:], b[2:]))
    f = np.array([1., .7, .5, .35, 0., .1, .4, 0.])
    checks["direction_response_mirrors"] = (
        raw_response(3, f, 1., .8, 0., np.zeros(8)) ==
        raw_response(3, f, 1., -.8, 0., np.zeros(8)))
    checks["a1_same_coefficient_set"] = np.array_equal(np.sort(GAINS), np.sort(GAINS[::-1]))
    # Mature predictor responds to moving tracks even when the angular module is absent.
    track = np.array([1., 2.5, 0., -.6, 0., .2, .01, .02, 0., 1.])
    _, _, feasible = select(robot, track, 1., np.array([2.,1.,2.,1.,2.,.2]), parameters)
    checks["dynamic_track_constrains_candidates"] = feasible < 99
    if not all(checks.values()):
        raise AssertionError(checks)
    return {name: bool(value) for name, value in checks.items()}
