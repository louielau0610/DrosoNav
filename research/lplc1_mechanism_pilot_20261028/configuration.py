"""Protocol constants and explicit implementation choices; no historical imports."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = {"B0": 0, "B1": 1, "B2": 2, "M": 3, "A0": 4, "A1": 5}
CONFIG = {
    "protocol": "../mechanism_selection_20261028/experiment_plan.md",
    "authority": "User confirmed existing experiment_plan.md on 2026-10-28.",
    "date": "2026-10-28",
    "dt": 0.05, "timeout": 25.0, "radius": 0.2, "goal": [11.0, 0.0],
    "initial": [1.0, 0.0, 0.0, 1.0, 0.0],
    "vmax": 1.0, "wmax": 1.5, "acceleration": 1.0, "deceleration": 1.5,
    "angular_acceleration": 3.0, "goal_tolerance": 0.3,
    "fov": float(np.pi), "sensor_range": 6.0, "history": 0.5,
    "tau_observation": 0.1, "tau_module": 0.1, "angle_sigma": float(np.deg2rad(.5)),
    "range_sigma": {"C": .03, "D": .25}, "dropout_duration": .3,
    "omega0": .5, "inhibition_lambda": .8, "inhibition_sigma": float(np.pi / 6),
    "angular_bins": 12, "expansion_floor": .02, "expansion_onset": .5,
    "expansion_span": 1.0, "horizon": 2.0, "velocity_samples": [9, 11],
    "margin": .05, "obstacle_speed_bound": 1.6,
    "thresholds": [round(i*.05, 2) for i in range(20)],
    "b1_widths_degrees": [30, 60], "b2_regularization": [.01, .1, 1.0],
    "false_slow_budget": .05,
    "splits": {"development": [60, 1101], "calibration": [120, 2201],
               "test": [420, 3301]},
    "bootstrap_repetitions": 2000, "bootstrap_seed": 4401,
    "weights": [2., 1., 2., 1., 2., .2],
    "implementation_choices": {
        "integration": "Acceleration-limited midpoint unicycle; linear interpolation within each 50ms segment.",
        "collision": "Exact minimum relative distance on each executed or predicted linear segment.",
        "mirrored_noise": "Same standard-normal stream; bearing noise changes sign under reflection.",
        "track_expiry": "Discard metric track after 0.5s out of view; retain during visible range dropout.",
        "radius_smoothing_tau": .1,
        "velocity_standard_error": "Known measurement-noise scale divided by sqrt(centered time sum of squares).",
        "b2_internal_split": "Calibration base ID modulo 4: 0 validation, others fitting.",
        "tie_break": "Goal cost, then smallest absolute angular command, then forward preference.",
        "timing": "Every twentieth control step, all configurations, excluding JIT compilation.",
        "test_policy": "Generate and run only after pretest freeze; no threshold sweep.",
    },
}


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")


def parameters(config):
    """Packed numeric settings shared by all compiled kernels."""
    return np.array([
        config["expansion_floor"], config["expansion_onset"], config["expansion_span"],
        config["tau_observation"], config["margin"], config["horizon"],
    ], dtype=float)
