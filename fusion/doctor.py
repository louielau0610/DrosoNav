"""Local dependency/model/deployment preflight; no network or installation."""
import sys,json,platform,importlib.metadata,subprocess
from pathlib import Path
from .models import ROOT,native_binding

def inspect():
    packages={}
    for name in ['numpy','scipy','pandas','pytest']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    try:import rclpy;ros=True
    except ImportError:ros=False
    return dict(python=platform.python_version(),executable=sys.executable,packages=packages,ros_import=ros,native_binding=native_binding()==json.loads((ROOT/'profiles/native_binding.json').read_text()),cpp_engine_source=(ROOT/'neural/lif_kernel.cc').exists(),gazebo_watchdog_built=(ROOT/'gazebo/command_watchdog/build/libcommand_watchdog.so').exists(),hardware_actuation_available=False)
def main():
    result=inspect();pins={}
    for line in (ROOT/'requirements.lock').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            name,version=line.strip().split('==');pins[name]=version
    mismatches={}
    for name,version in pins.items():
        try:actual=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:actual=None
        if actual!=version:mismatches[name]=dict(expected=version,actual=actual)
    result['dependency_mismatches']=mismatches
    result['rate_accelerator_built']=(ROOT/'support/_rate_kernel.so').exists()
    result['passed']=not mismatches and result['ros_import'] and result['native_binding'] and result['rate_accelerator_built'] and result['gazebo_watchdog_built']
    print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(2)
if __name__=='__main__':main()
