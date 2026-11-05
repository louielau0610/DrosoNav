"""Stage-limited E4 physical information probes."""
import argparse
from .e4_probe import run_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["probe", "history"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1142201)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--amplitude", type=float, default=.10)
    parser.add_argument("--pulse", type=float, default=.10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_probe(args.out, args.seed, args.count, args.amplitude, args.pulse,
              args.workers, natural=args.stage == "history")


if __name__ == "__main__":
    main()
