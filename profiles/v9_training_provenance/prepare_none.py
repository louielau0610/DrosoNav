import sys,os,json,subprocess,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];out=HERE/'none_calibration';out.mkdir(exist_ok=False);env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PRIMARY_SKIP_UNPAIRED='1')
def run(script,*args):
 with (out/'run.log').open('a') as log:subprocess.run(['/usr/bin/python3',str(HERE/'calibrate_none.py'),script,*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
run('pilot_v7.py',out/'states','original');run('refine_v8.py',out/'states',out/'calibration','original');p=out/'candidate';p.mkdir();d=dict(np.load(out/'calibration/original.npz'));d['recurrence_mode']=np.array('none');np.savez(p/'original.npz',**d);cfg=json.loads((out/'calibration/protocol.json').read_text());cfg.update(version=9,primary_pair_reference=True,test_seed=29002,time_samples_per_episode=2,graphs=['original'],recurrence_mode='none');(p/'protocol.json').write_text(json.dumps(cfg,indent=2))
run('signals.py',p,'original');run('paired_holdout.py',p,'original');print('NONE COMPLETE',p,flush=True)
