"""Same 400 episode training budget/validation/encoding, only recurrence removed."""
import sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'neural'),str(ROOT/'experiments/neural_primary_20261021')]
import network_factory
original=network_factory.make_network
def make(*a,**kw):kw['recurrence_mode']='none';return original(*a,**kw)
network_factory.make_network=make
script=sys.argv.pop(1);sys.argv[0]=str(ROOT/'experiments/neural_primary_20261021'/script);runpy.run_path(sys.argv[0],run_name='__main__')
