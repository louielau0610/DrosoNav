"""One targeted check of unchanged E5 feedback and exact snapshot branching."""
import json
from pathlib import Path
import numpy as np
from .e5_control import rollout as old_rollout
from .e5_recruitment import worlds
from .e6_control import E5, ROOT, rollout, actor_for
from .e6_train import collect_anchors, branch_cost
from .e4_world import TransientFaultPlant


def main():
    out = ROOT/"go2_e6_validation_20261104_01"
    out.mkdir(exist_ok=False)
    w = worlds(1341102,1)[0]
    _, old = old_rollout("current",3501,w,1,E5)
    _, new = rollout("e5_current",3601,w,1,None)
    differences = {key:float(np.max(np.abs(old[key]-new[key]))) for key in ("raw","body","eta","error")}
    assert max(differences.values()) == 0., differences
    plant = TransientFaultPlant([])
    anchor = collect_anchors(plant,actor_for("e5_current",3601,None),w,1)[0]
    first = branch_cost(plant,anchor,w,17,.1)
    second = branch_cost(plant,anchor,w,17,.1)
    assert np.array_equal(first,second), (first,second)
    result = dict(e5_reproduction_max_differences=differences,exact_branch_replay=True,
        physical_episodes=2,source_runs=1,physical_branches=2,
        branch_observed_seconds=first[-1]+second[-1],world_seed=1341102)
    (out/"validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__": main()
