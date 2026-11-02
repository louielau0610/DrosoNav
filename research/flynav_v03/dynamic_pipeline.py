"""Sequential, logged execution of the registered experiment after a successful gate."""
import argparse
import subprocess
import sys
from research.flynav_v03.features import ROOT
from research.flynav_v03.experiment import save_json


def run(out_name):
    out=ROOT/out_name
    stages=[('freeze','dynamic_run',['--stage','freeze']),('train','dynamic_run',['--stage','train']),
        ('evaluate','dynamic_evaluate',['--stage','evaluate']),('timing','dynamic_evaluate',['--stage','timing']),('report','dynamic_report',[])]
    completed=[]
    for stage,module,extra in stages:
        print('START',stage,flush=True)
        with (out/'logs'/f'{stage}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B','-m','research.flynav_v03.'+module,'--out',out_name,*extra],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        completed.append(stage);save_json(out/'pipeline_status.json',dict(completed=completed,current=stage));print('COMPLETE',stage,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(a.out)
