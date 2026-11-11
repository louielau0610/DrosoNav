"""First closed-loop use of the measured information increment.

An ordinary ridge state estimator is COMMON to both neural/non-neural columns.
It is not a connectome claim. The experimental local motif stays separately
identifiable. This pilot does not substitute for a trained recurrent comparator.
"""
from collections import deque
from dataclasses import asdict
from pathlib import Path
import numpy as np

from common.go2w.navigation import DT, LocalModule
from common.go2w.sensory_interface import features

ROOT = Path(__file__).resolve().parent


class SensoryControl:
    def __init__(self, method, parameters, gain, model_path):
        architecture, interface = method.split("_")
        self.architecture, self.interface = architecture, interface
        self.local = LocalModule(dict(filter="no_inhibition", motif="motif", pi="pi", cut="no_inhibition")[architecture], parameters)
        kind = "error_history" if interface == "error" else "expanded_history"
        with np.load(model_path) as data:
            self.mean = data[kind+"_mean"].copy()
            self.std = data[kind+"_std"].copy()
            self.coef = data[kind+"_coef"].copy()
        self.history = deque(maxlen=20)
        self.previous_command = np.zeros(2)
        self.feature = np.zeros(20)
        self.scores = np.zeros(3)
        self.gain = gain
        self.packet = None

    @property
    def x(self):
        return self.local.x

    @property
    def last(self):
        return self.local.last

    def set_proprio(self, packet):
        self.packet = packet

    def update(self, desired, measured):
        self.feature = features(desired, dict(twist=measured), self.packet, self.previous_command)
        return self.step_feature(desired, measured, self.feature)

    def step_feature(self, desired, measured, feature):
        """Explicit numerical replay entry; physical runs use update above."""
        self.feature = np.asarray(feature).copy()
        current = self.feature[:2] if self.interface == "error" else self.feature
        self.history.append(current.copy())
        window = np.asarray(self.history)
        z = np.r_[current, window[-5:].mean(axis=0), window.mean(axis=0)]
        raw = np.r_[(z-self.mean)/self.std, 1.]@self.coef
        clipped = np.clip(raw, 0., 1.)
        self.scores = clipped/max(1e-8, clipped.sum())
        # Testable engineering hypothesis: attenuate incremental compensation
        # during traction loss, strengthen it for inferred persistent drive lag.
        # These are bounded evidence scores, NOT calibrated probabilities.
        scale = np.clip(1.+self.gain*(self.scores[2]-self.scores[1]), .25, 1.75)
        adjusted_error = (np.asarray(desired)-measured)*scale
        # Preserve the shared tracker command. Only local feedback sees the
        # adjusted error; adding the offset to desired would change feedforward.
        virtual_measured = np.asarray(desired)-adjusted_error
        command = self.local.update(desired, virtual_measured)
        self.previous_command = command.copy()
        return command

    def metadata(self):
        return dict(**self.local.metadata(), architecture=self.architecture, interface=self.interface,
                    estimator="ordinary fixed class-weighted ridge; shared between architectures; trained only on stage-1 development trajectories",
                    estimator_coefficients=int(self.coef.size), estimator_normalization_values=int(self.mean.size+self.std.size),
                    estimator_history_frames=20, estimator_input_dimensions=2 if self.interface == "error" else 20,
                    sensory_gain=self.gain, scores="clipped normalized evidence, not calibrated probabilities",
                    biological_claim="only existing opponent inhibitory local topology; sensing-to-error modulation is an engineering hypothesis",
                    trained_recurrent_comparator=False)
