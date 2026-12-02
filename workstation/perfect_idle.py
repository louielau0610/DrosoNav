"""Wait for an idle workstation and discard a timing attempt affected by competing work."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from workstation.perfect_common import ROOT, read, write


def snapshot():
    cpu={}
    for line in Path("/proc/stat").read_text().splitlines():
        cols=line.split()
        if cols and cols[0].startswith("cpu"):
            parts=list(map(int,cols[1:9]))
            cpu[cols[0]]=sum(parts),sum(parts[3:5])
    procs={}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields=path.read_text().rsplit(")",1)[1].split()
            procs[(int(path.parent.name),int(fields[19]))]=int(fields[11])+int(fields[12])
        except (OSError,ValueError,IndexError):
            continue
    return cpu,procs,time.monotonic()


def busy_processes():
    output=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name",
                                   "--format=csv,noheader,nounits"],text=True)
    busy=[]
    for row in output.splitlines():
        pid,_,exe=row.partition(",")
        if pid.strip().isdigit() and exe.strip()!="/opt/uuyc/bin/uuyc_server":
            busy.append(int(pid))
    for f in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args=f.read_bytes().split(b"\0")
        except OSError:
            continue
        if any(m in args for m in (b"channel_competition.train_e2e",b"channel_competition.paper_benchmark",
                                   b"workstation.perfect_go2w",b"workstation.perfect_bc",b"channel_competition.paper_latency")):
            busy.append(int(f.parent.name))
    return sorted(set(busy))


def utilization(before,after,ignore=()):
    cpu,procs,start=before
    endcpu,endproc,end=after
    vals={k:100*(1-(endcpu[k][1]-v[1])/max(1,endcpu[k][0]-v[0])) for k,v in cpu.items()}
    top=max((100*(endproc[k]-v)/(end-start)/os.sysconf("SC_CLK_TCK") for k,v in procs.items()
             if k in endproc and k[0] not in ignore),default=0.)
    return vals,top


def main():
    cpu=min(os.sched_getaffinity(0))
    while True:
        b=snapshot()
        busy=busy_processes()
        time.sleep(20)
        a=snapshot()
        pct,top=utilization(b,a)
        if busy or busy_processes() or max(pct["cpu"],pct[f"cpu{cpu}"])>=6 or top>=25:
            continue
        # Reuse fully observed quiet windows on the same core. Keep any later
        # samples from an interrupted monitoring interval as excluded diagnostics.
        attempts=ROOT/"compute_attempts"
        candidates=sorted(attempts.glob("*/observed_idle.json"))
        directory=attempts/datetime.now().strftime("%Y%m%d_%H%M%S")
        if candidates:
            mark=read(candidates[-1])
            if mark["cpu"]==cpu:
                directory=candidates[-1].parent
                paths=[*directory.glob("shared_cases/*.json"),*directory.glob("pilot/*/*/paper_episode.json")]
                for path in paths:
                    if path.stat().st_mtime_ns>mark["verified_through_ns"]:
                        excluded=directory/"unverified"/str(time.time_ns())/path.relative_to(directory)
                        excluded.parent.mkdir(parents=True,exist_ok=True)
                        path.replace(excluded)
        directory.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,DROSONAV_TIMING_DIR=str(directory))
        accepted=True
        write(directory/"observed_idle.json",dict(cpu=cpu,verified_through_ns=time.time_ns()))
        with (directory/"timing.log").open("a") as log:
            run=subprocess.Popen(["taskset","-c",str(cpu),sys.executable,"-u","-m","workstation.perfect_compute","measure"],
                                  stdout=log,stderr=log,env=env)
            while run.poll() is None:
                b=snapshot()
                try:
                    run.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
                a=snapshot()
                _,competing=utilization(b,a,(run.pid,os.getpid()))
                ended_ns=time.time_ns()
                if busy_processes() or (a[2]-b[2]>2 and competing>=30):
                    if run.poll() is None:
                        run.terminate()
                        run.wait()
                    accepted=False
                    break
                write(directory/"observed_idle.json",dict(cpu=cpu,verified_through_ns=ended_ns))
            if accepted and run.returncode:
                raise RuntimeError(f"CPU timing failed; inspect {directory}/timing.log")
        write(directory/"idle.json",dict(accepted=accepted,logical_cpu=cpu,preflight_host_busy_pct=pct["cpu"],
               preflight_core_busy_pct=pct[f"cpu{cpu}"],preflight_peak_process_pct=top,preflight_window_s=20))
        if accepted:
            write(ROOT/"t1_compute_v2.json",dict(**read(directory/"measurement.json"),idle=read(directory/"idle.json")))
            return


if __name__=="__main__":
    main()
