"""Render a fixed frozen Go2 case and record load-bearing contacts without retraining."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
import torch
from .control import Go2Plant, Settings
from .experiment import load_nn, METHODS
from .run import episode


class ContactRecorder(Go2Plant):
    """Passive contact-force observer; the original control observations are unchanged."""
    def __init__(self, settings, visual):
        super().__init__(settings, visual=visual)
        self.loads = []
        self.steps = 0

    def step(self, target):
        super().step(target)
        self.steps += 1
        if self.steps % 10:
            return
        forces = np.zeros(4)
        wrench = np.zeros(6)
        for contact_index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, contact_index, wrench)
            for j, geom in enumerate(self.geoms):
                if geom in (contact.geom1, contact.geom2):
                    forces[j] += max(0., wrench[0])
        self.loads.append(np.r_[self.data.time-1., forces, self.data.site_xpos[self.sites, 2]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="functional_memory")
    parser.add_argument("--seed", type=int, default=801)
    parser.add_argument("--case", default="test549301_0_nominal")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = json.loads((args.study/"confirmation/worlds.json").read_text())
    case = next(w for w in cases if w["id"] == args.case)
    args.output.mkdir(parents=True, exist_ok=False)
    plant = ContactRecorder(Settings(**case["settings"]), args.video)
    policy = load_nn(args.study, args.method, args.seed, "es16")
    metric, trace = episode(policy, plant=plant, duration=8., phase0=case["phase0"],
        profile=case["profile"], disturbance=case.get("disturbance"),
        video=args.output/"motion.mp4" if args.video else None)
    np.savez_compressed(args.output/"trajectory.npz", **trace)
    loads = np.asarray(plant.loads)
    np.savetxt(args.output/"contact_forces.csv", loads, delimiter=",", comments="",
        header="time,FL_force,RL_force,FR_force,RR_force,FL_z,RL_z,FR_z,RR_z")
    observed = loads[loads[:, 0] >= 1.]
    metric.update(method=args.method, seed=args.seed, case_id=args.case,
        scope="Visualization and passive diagnosis of an already evaluated fixed case; not a new independent sample",
        mean_loaded_feet=float((observed[:, 1:5] > 1.).sum(1).mean()),
        foot_world_z_min=observed[:, 5:].min(0).tolist(), foot_world_z_max=observed[:, 5:].max(0).tolist())
    (args.output/"metrics.json").write_text(json.dumps(metric, indent=2), encoding="utf-8")
    print(json.dumps(metric), flush=True)


if __name__ == "__main__":
    main()
