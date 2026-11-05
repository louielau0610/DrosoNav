"""E5 decision objectives, coordinated physical candidates and continuous control."""
import argparse
from .e5_recruitment import collect_branches,load_branches
from .e5_decision import fit_decisions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("branches");b.add_argument("--out",required=True)
    b.add_argument("--seed",type=int,default=1242201);b.add_argument("--count",type=int,default=16)
    b.add_argument("--pulses",type=float,nargs="+",default=[1.2]);b.add_argument("--cloned",action="store_true")
    b.add_argument("--workers",type=int,default=8)
    b.add_argument("--broad",action="store_true")
    t=sub.add_parser("fit");t.add_argument("--train",required=True);t.add_argument("--dev",required=True);t.add_argument("--out",required=True)
    c=sub.add_parser("control");c.add_argument("--out",required=True);c.add_argument("--models",required=True)
    c.add_argument("--seed",type=int,default=1242202);c.add_argument("--count",type=int,default=16)
    c.add_argument("--seeds",type=int,nargs="+",default=[3501,3502]);c.add_argument("--methods",nargs="+")
    c.add_argument("--scale",type=float,default=1.);c.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    if a.command=="branches":collect_branches(a.out,a.seed,a.count,tuple(a.pulses),a.cloned,a.workers,a.broad)
    elif a.command=="fit":
        r,x,y=load_branches(a.train);rd,xd,yd=load_branches(a.dev)
        fit_decisions(r,x,y,rd,xd,yd,a.out,seeds=(3501,3502,3503,3504,3505))
    elif a.command=="control":
        from .e5_control import evaluate
        evaluate(a.out,a.models,a.seed,a.count,a.methods,tuple(a.seeds),a.scale,a.workers)


if __name__=="__main__":main()
