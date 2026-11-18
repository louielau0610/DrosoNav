"""Export and verify the paired sensor histories used to resume the restart study."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common.experiment import save_json
from common.go2.localization import DT
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_learning import read
from channel_competition.restart_learning import BASE, EVIDENCE


REPORT = EVIDENCE / "restart_response_01.json"
INDEX = EVIDENCE / "restart_response_01_resume.json"
PACKET = EVIDENCE / "restart_response_01_replay.npz"
MODELS = {"v21": BASE, "v27": Path("channel_competition/models/restart_response_01/v27.pt")}


def paired_sources(report):
    training = report["onset_training"]["episodes"]
    return {
        "recovered_26p2": {name: training[key][0] for name, key in (("v21", "v21"), ("v27", "onset"))},
        "missed_22p2": {name: training[key][2] for name, key in (("v21", "v21"), ("v27", "onset"))},
        "original_27": {name: report["original_restart"][name] for name in MODELS},
        "new_crossing": {name: report["interleaved_regression"][name] for name in MODELS},
    }


def replay_arrays(path):
    episode = read(path.with_suffix(".json"))
    trace = read(Path(episode["controller"]["trace"]))
    arrays = {"time_s": np.array([s["time_s"] for s in trace])}
    for field in ("observation", "objects", "command", "motion_reliability", "anticipated_brake"):
        arrays[field] = np.asarray([s[field] for s in trace], dtype=np.float32)
    ids = {name: index for index, name in enumerate(episode["object_names"])}
    labels = np.full(arrays["objects"].shape[:2], -1, dtype=np.int16)
    for row, step in zip(labels, trace):
        names = step["object_identities"]
        row[:len(names)] = [ids[name] for name in names]
    arrays["slot_label"] = labels
    with np.load(path) as saved:
        arrays["sensor_replay"] = saved["sensor_replay"]
        detections = saved["obstacle_replay"]
        arrays["detections"] = np.column_stack((detections[:, :2], detections[:, 3:], saved["orientation_replay"][:, 3]))
        arrays["detection_label"] = detections[:, 2].astype(np.int16)
        steps = np.rint(saved["time"] / DT).astype(int)
        decision_steps = np.rint(arrays["time_s"] / DT).astype(int)
        arrays["observed_pose"] = saved["observed_pose"][np.searchsorted(steps, decision_steps)]
    return arrays, episode


def export():
    descriptions = {}
    arrays = {}
    for case, pair in paired_sources(read(REPORT)).items():
        descriptions[case] = {}
        for version, row in pair.items():
            path = Path(row["source"])
            values, episode = replay_arrays(path)
            prefix = f"{case}/{version}/"
            arrays.update({prefix + name: value for name, value in values.items()})
            descriptions[case][version] = dict(prefix=prefix, environment_seed=episode["seed"],
                intent_seed=row.get("intent_seed"), decisions=len(values["time_s"]),
                safe=episode["safe_completed"], source=path.as_posix(), object_names=episode["object_names"])
    np.savez_compressed(PACKET, **arrays)
    save_json(INDEX, dict(packet=PACKET.as_posix(), report=REPORT.as_posix(), episode_count=8,
        cases=descriptions, models={name: path.as_posix() for name, path in MODELS.items()},
        sensors=dict(time_s="Recorded decision time", observation="13 float32 ego features",
            objects="8 slots by 12 float32 fields in the recorded decision order", observed_pose="x, y, yaw at decision time",
            sensor_replay="Arrival tick, measured gyro, landmark tick, two landmark bearings, estimated x and y, world vx and vy",
            detections="Arrival tick, sample tick, relative x, relative y, radius, relative yaw. Ticks are 20 ms.",
            labels="The separate slot_label and detection_label arrays index simulator object names for scoring and offline inspection. "
                   "Use the causal detections or decision features to build a tracker.",
            command="Recorded forward m/s and yaw rad/s in deployment sampling"),
        next_step="Compare recent motion of individually associated detections on these four pairs before a new physical course. "
                  "Use the five unused seeds in recruitment_fit.confirmation only as a subsequent paired check."))


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    models = {name: model_from_checkpoint(torch.load(path, map_location="cpu", weights_only=True)).eval()
              for name, path in MODELS.items()}
    cases = read(INDEX)["cases"]
    with np.load(PACKET, allow_pickle=False) as packet:
        for case, pair in cases.items():
            for version, info in pair.items():
                prefix = info["prefix"]
                time, ego, objects, command = (packet[prefix + key]
                                               for key in ("time_s", "observation", "objects", "command"))
                model = models[version]
                state = model.initial(1)
                seed = info["intent_seed"]
                generator = torch.Generator().manual_seed(info["environment_seed"] + 100003 if seed is None else seed)
                steps = np.rint(time / DT).astype(int)
                intervals = np.r_[model.p.step_s, np.diff(steps) * DT]
                actual = []
                for obs, obs_objects, dt in zip(ego, objects, intervals):
                    action, state, _ = model.step(torch.from_numpy(obs)[None], torch.from_numpy(obs_objects)[None],
                                                  state, dt=float(dt), generator=generator)
                    actual.append(action[0].numpy())
                np.testing.assert_array_equal(np.asarray(actual), command, err_msg=f"{case} {version}")
                print(f"{case} {version}: {len(time)} recorded commands reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify"))
    args = parser.parse_args()
    (export if args.action == "export" else verify)()
