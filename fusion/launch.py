"""Launch/monitor controller and independent gate; no vehicle topic or hardware mode."""
import argparse,subprocess,sys,time,signal,os,json
from pathlib import Path
from .config import Config
from .models import ROOT

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'profiles/service_shadow.json'));p.add_argument('--log-dir',required=True);a=p.parse_args();cfg=Config.load(a.config);out=Path(a.log_dir);out.mkdir(exist_ok=False,parents=True)
 (out/'resolved_config.json').write_text(json.dumps(cfg.__dict__,indent=2));processes=[];files=[]
 try:
  for role in ['gate','controller']:
   f=(out/(role+'.log')).open('w');files.append(f);processes.append(subprocess.Popen([sys.executable,'-m','fusion.service','--config',str(Path(a.config).resolve()),'--role',role,'--ros-args','-p','use_sim_time:='+str(cfg.mode=='gazebo').lower()],stdout=f,stderr=subprocess.STDOUT))
  while all(p.poll() is None for p in processes):time.sleep(.1)
  raise RuntimeError('Service process exited; both processes will stop')
 except KeyboardInterrupt:pass
 finally:
  for proc in reversed(processes):
   if proc.poll() is None:
    proc.send_signal(signal.SIGINT)
    try:proc.wait(timeout=4)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
  for f in files:f.close()
if __name__=='__main__':main()
