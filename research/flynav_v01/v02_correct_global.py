"""Correct only global-rectification ablation; preserve initial extraction arrays."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from research.flynav_v01.lplc2_v02 import LocalOpponent
from research.flynav_v01.v02_benchmark import ROOT,MODULE
from research.flynav_v01.v02_scenes import frames
from research.flynav_v01.vision import VisualEncoder


def run(output):
    config=json.loads((output/'v02_config.json').read_text(encoding='utf-8'))
    video=json.loads((output/'video_config.json').read_text(encoding='utf-8'))
    (output/'rectification_revision').mkdir(exist_ok=True)
    for name in ['lplc2_v02.py','v02_correct_global.py','v02_benchmark.py','v02_protocol.md']:
        shutil.copy2(MODULE/name,output/'rectification_revision'/name)
    for prefix,scene_file,settings in [('features','scenes.json',config),
        ('old_reference_features','old_reference_scenes.json',json.loads((ROOT/config['old_reference']/'collision_config.json').read_text(encoding='utf-8')))]:
        scenes=json.loads((output/scene_file).read_text(encoding='utf-8'))
        local=LocalOpponent(video['image_shape'],video['radial'],config)
        encoder=VisualEncoder(video['image_shape'],**video['encoder'])
        values=[]
        for index,scene in enumerate(scenes):
            encoder.reset();local.reset();sequence=[]
            for frame in frames(scene,settings,video['image_shape']):
                enc=encoder.step(frame,1/settings['fps'])
                if enc['ready']:
                    v,_=local.step_selected('L2-global-rect',enc['flow'],enc['flow_valid'],1/settings['fps'])
                    sequence.append(v)
            values.append(sequence)
            if (index+1)%200==0:print(f'Global-rectification correction {prefix}: {index+1}/{len(scenes)}',flush=True)
        archive=np.load(output/(prefix+'.npz'))
        arrays={k:archive[k] for k in archive.files}
        old=arrays['L2-global-rect']
        replacement=np.array(values)
        if not np.array_equal(np.isfinite(old),np.isfinite(replacement)):
            raise ValueError('Rectification correction unexpectedly changed observation support.')
        arrays['L2-global-rect']=replacement
        np.savez_compressed(output/(prefix+'_for_evaluation.npz'),**arrays)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    run(Path(parser.parse_args().out))
