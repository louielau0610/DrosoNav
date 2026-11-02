import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from research.flynav_v03.dopamine import DopamineMemory,replay_controls


class DopamineChecks(unittest.TestCase):
    def config(self):
        return json.loads((Path(__file__).with_name('dopamine_config.json')).read_text())

    def test_paired_specificity_no_us_and_backward(self):
        config=self.config();cue=np.zeros(config['kc_units']);cue[:12]=1
        other=np.zeros_like(cue);other[30:42]=1
        paired=DopamineMemory(config);blank=DopamineMemory(config);backward=DopamineMemory(config)
        backward.update(np.ones(2),.2)
        for model in [paired,blank,backward]:
            model.trace(cue,np.ones(2),.1)
        paired.update(np.ones(2),.2)
        blank.update(np.zeros(2),.2)
        self.assertLess(paired.readout(cue[None]).mean(),paired.readout(other[None]).mean())
        np.testing.assert_array_equal(blank.weights,blank.initial)
        np.testing.assert_array_equal(backward.weights,backward.initial)
        np.testing.assert_array_equal(paired.weights[~paired.support],0)

    def test_terminal_pulse_reset_and_frozen(self):
        model=DopamineMemory(self.config());model.trace(np.ones(256),np.ones(2),.1)
        model.event(True);change=model.terminal_feedback(dt=.1)
        self.assertGreater(change,0)
        np.testing.assert_allclose(model.total_dose,[.2,.2])
        learned=model.weights.copy();model.reset_episode()
        np.testing.assert_array_equal(model.weights,learned)
        np.testing.assert_array_equal(model.eligibility,0)
        model.update(np.ones(2),.1,plastic=False)
        np.testing.assert_array_equal(model.weights,learned)

    def test_equal_dose_replay_and_roundtrip(self):
        cfg=self.config();pre=np.zeros((20,256));pre[:4,:12]=1
        post=np.ones((20,2));dan=np.zeros((20,2));dan[4:6]=1
        arms=replay_controls(pre,post,dan,.1,cfg,41)
        np.testing.assert_allclose(arms['paired'].total_dose,arms['time_shifted'].total_dose)
        np.testing.assert_array_equal(arms['no_dopamine'].weights,arms['no_dopamine'].initial)
        self.assertFalse(np.array_equal(arms['paired'].weights,arms['frozen'].weights))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'memory.npz';arms['paired'].save(path)
            restored=DopamineMemory.load(path)
            np.testing.assert_array_equal(restored.weights,arms['paired'].weights)
            x=np.zeros(97)
            self.assertEqual(restored.decide(x,True)[0],arms['paired'].decide(x,True)[0])


if __name__=='__main__':unittest.main()
