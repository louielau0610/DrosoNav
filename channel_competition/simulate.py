"""Evaluate v37 on a legged Go2 in MuJoCo using a saved course and paired seeds."""

import argparse
import json
from pathlib import Path

from channel_competition.bio_navigation import DEFAULT_CHECKPOINT
from channel_competition.bio_simulation import navigate, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path(__file__).with_name("data") / "four_walls.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True, help="New episode directory")
    parser.add_argument("--record-video-states", action="store_true")
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    plan = protocol("object_axis")
    plan.update(
        deadline_s=110.0,
        stop_on_contact=True,
        align_start_after_warmup=True,
        intent_seed=case["intent_seed"],
        bio_checkpoint=str(args.checkpoint.resolve()),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    navigate((args.output, case["spec"], case["seed"], plan, args.record_video_states))


if __name__ == "__main__":
    main()
