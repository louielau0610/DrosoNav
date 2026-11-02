"""Data extraction, lag direction and animal isolation checks on synthetic fixtures."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from .ephys_prefix import MatSource
from .physiology_pilot import nested_comparison


class PhysiologyTests(unittest.TestCase):
    def test_numeric_prefix_reader_matches_original_mat_arrays(self):
        # Synthetic source fixtures, not observed neuron/animal data.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for compressed in [False,True]:
                local = root/str(int(compressed))
                local.mkdir()
                path = local/"fixture.mat"
                values = dict(ball_SR=np.array([[100]],dtype=np.int32),
                              ephys_A=np.linspace(-45,12,1000).reshape(-1,1),
                              t_ball=(np.arange(1000)/100).reshape(1,-1))
                savemat(path,values,do_compression=compressed)
                source = MatSource(dict(id=int(compressed),name=path.name,bytes=path.stat().st_size),root)
                headers = source.headers()
                self.assertEqual(set(headers),set(values))
                for key,expected in values.items():
                    np.testing.assert_array_equal(source.values(headers[key],120),expected.ravel()[:120])

    def test_outer_animal_targets_do_not_choose_its_model(self):
        rng = np.random.default_rng(3036)
        records = {}
        for j in range(4):
            x = rng.normal(size=(240,2))
            y = 2*x[:,0]-x[:,1]+rng.normal(size=240)
            records[str(j)] = dict(x=x,y=y,valid=np.ones(240,dtype=bool),t=np.arange(240)/100)
        with tempfile.TemporaryDirectory() as directory:
            first,second = Path(directory)/"first",Path(directory)/"second"
            first.mkdir(); second.mkdir()
            nested_comparison(records,first)
            records["0"]["y"] = rng.normal(100,5,240)
            nested_comparison(records,second)
            a = [r for r in json.loads((first/"fold_models.json").read_text()) if r["heldout"]=="0"]
            b = [r for r in json.loads((second/"fold_models.json").read_text()) if r["heldout"]=="0"]
            self.assertEqual(a,b)
            for model in ["static","shape_constrained","generic_two_pole"]:
                np.testing.assert_array_equal(np.load(first/"predictions"/"0.npz")[model],
                                              np.load(second/"predictions"/"0.npz")[model])

    def test_author_lag_convention_with_known_delayed_signal(self):
        path = Path(__file__).parent/"biology"/"elife_102230"/"author_reference"/"filter_tools.py"
        spec = importlib.util.spec_from_file_location("author_filter_test",path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        x = np.random.default_rng(3037).normal(size=2000)
        for delay in [0,5,12,-7]:
            y = np.roll(x,delay)
            kernel,lags = module.get_linear_filter(x,y,window_length=.5,sample_rate=100,freq_cut=12.5)
            physical_delay = lags[np.argmax(np.abs(kernel))]+.01
            self.assertAlmostEqual(float(physical_delay),delay/100,places=2)


if __name__ == "__main__":
    unittest.main()
