"""Measure track-specific onset and braking on the eight frozen development histories."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_simulation import protocol
from channel_competition.encounter_learning import read
from channel_competition.object_motion import object_history
from channel_competition.restart_replay import INDEX, MODELS, PACKET
from channel_competition.retention_learning import courses
from common.experiment import save_json
from common.go2.detection_association import DetectionAssociation, nearest_matches
from common.go2.dynamic_sensing import ObstacleTracks
from common.go2.heading import HeadingEstimator, HeadingParameters
from common.go2.localization import DT


RUN = Path("channel_competition/results/object_motion_01")
WINDOWS = {"recovered_26p2": ("restart_3", 26.2), "missed_22p2": ("restart_3", 22.2),
           "original_27": ("restart_3", 27.), "new_crossing": ("crossing_1", 8.44)}


def replay_association(data, heading_prior):
    """Inputs include sensor packets and recorded slot centers. Labels are excluded."""
    config = protocol("object_axis")
    estimator = HeadingEstimator(HeadingParameters(**config["estimator"]), initial_heading=heading_prior)
    tracks = ObstacleTracks()
    association = DetectionAssociation()
    history = {}
    boxes = defaultdict(list)
    for arrival, stamp, x, y, radius, yaw in data["detections"]:
        # The replay packet stores radius and axis. The Kalman position filter uses only centers.
        boxes[int(arrival)].append((int(stamp), dict(relative=np.array([x,y]), radius=radius,
                                                     relative_yaw=yaw, half_size=())))
    decision_rows = {int(round(t/DT)): i for i,t in enumerate(data["time_s"])}
    slot_keys = np.zeros(data["objects"].shape[:2], dtype=int)
    detection_keys = []
    axis_keys = []
    heading_errors = []
    for sensor in data["sensor_replay"]:
        step = int(sensor[0])
        packets = boxes.get(step, [])
        # Empty frames are present in the original 10 Hz sensor, with four ticks of delay.
        if step % 5 == 4:
            frame = dict(step=step-4, detections=[box for _,box in packets])
            if packets and any(stamp != frame["step"] for stamp,_ in packets):
                raise ValueError("Unexpected detection latency in archived course")
            frames = association.update([frame], tracks, history)
        else:
            frames = []
        heading_packets = []
        for frame in frames:
            heading_packets.append(dict(step=frame["step"], observations=[
                dict(identity=box["axis_identity"], bearing=box["relative_yaw"]) for box in frame["detections"]]))
            detection_keys.extend(box["identity"] for box in frame["detections"])
            axis_keys.extend(box["axis_identity"] for box in frame["detections"])
        xy = sensor[5:7] if np.isfinite(sensor[5:7]).all() else None
        estimator.update(sensor[1], heading_packets, step, position=xy, velocity=sensor[7:9])
        pose = np.r_[xy if xy is not None else [0.,0.], estimator.heading]
        history[step] = (pose, float(estimator.covariance[0,0]))
        history.pop(step-100, None)
        tracks.expire(step)
        if step in decision_rows:
            row = decision_rows[step]
            obs = data["objects"][row]
            valid = np.flatnonzero(obs[:,7])
            # Recover the frame of the recorded slots solely to pair measured XY coordinates.
            archived_pose = data["observed_pose"][row]
            heading_errors.append(abs(estimator.heading - archived_pose[2]))
            c,s = np.cos(archived_pose[2]),np.sin(archived_pose[2])
            centers = archived_pose[:2] + (4.*obs[valid,:2]) @ np.array([[c,s],[-s,c]])
            found = nearest_matches(centers, {k:t["x"][:2] for k,t in tracks.tracks.items()})
            slot_keys[row,valid] = [k or 0 for k in found]
    return slot_keys, np.asarray(detection_keys), np.asarray(axis_keys), max(heading_errors)


@torch.no_grad()
def measure(data, info, target, onset, prior, model):
    keys, detected, axes, heading_error = replay_association(data, prior)
    # Simulator labels enter only the offline association score and encounter windows below.
    votes = defaultdict(Counter)
    for key, truth in zip(detected, data["detection_label"], strict=True):
        votes[int(key)][int(truth)] += 1
    owners = {key:v.most_common(1)[0][0] for key,v in votes.items()}
    axis_owners = defaultdict(set)
    for axis, truth in zip(axes, data["detection_label"], strict=True):
        axis_owners[int(axis)].add(int(truth))
    labels = data["slot_label"]
    evaluated = [(int(k),int(label)) for k,label in zip(keys.ravel(),labels.ravel()) if label>=0]
    score = dict(detections=len(detected),assigned_slots=sum(k>0 for k,_ in evaluated),present_slots=len(evaluated),
                 correct_slots=sum(owners.get(k)==label for k,label in evaluated),
                 mixed_identity_tracks=sum(len(v)>1 for v in votes.values()),
                 minority_detections=sum(sum(v.values())-max(v.values()) for v in votes.values()),
                 mixed_heading_landmarks=sum(len(v)>1 for v in axis_owners.values()),
                 max_heading_difference_from_archive_rad=float(heading_error),
                 fragmented_truth_objects=sum(n>1 for n in Counter(owners.values()).values()))
    sources = []
    movements = []
    for i in range(0,len(keys),48):
        _,neural = model.features(torch.from_numpy(data["observation"][i:i+48]),torch.from_numpy(data["objects"][i:i+48]))
        sources.extend(neural["object_brake_sources"])
        movements.extend(neural["motion_reliability"])
    source = torch.stack(sources)
    movement = torch.stack(movements)
    # The raw object drives must recover the frozen model's nonlinear brake at every step.
    brake_error = (1.-torch.exp(-source.sum(1))-torch.from_numpy(data["anticipated_brake"])).abs().max().item()
    zero = torch.zeros((1,keys.shape[1]))
    state = (zero,zero,torch.ones_like(zero))
    times = data["time_s"]
    times_dt = np.r_[model.p.step_s, np.diff(np.rint(times/DT))*DT]
    global_background = torch.ones((1,1))
    global_near = torch.zeros((1,1))
    rows = defaultdict(list)
    for i,dt in enumerate(times_dt):
        current_keys = torch.tensor(keys[i:i+1])
        state,contrast,response = object_history(current_keys,movement[i:i+1],source[i:i+1],state,
                                                 dt,model.approach_floor,model.contrast_range)
        global_near,near_activity = model.approach(torch.from_numpy(data["anticipated_brake"][i:i+1]),global_near,dt)
        global_background,gcontrast,g_onset = model.motion_onset(movement[i:i+1].amax(-1,keepdim=True),global_background,dt)
        for name,value in (("local_contrast",contrast),("local_response",response),("local_near",state[1]),
                           ("global_contrast",gcontrast),("global_response",near_activity*g_onset)):
            rows[name].append(value[0].numpy())
    arrays = {k:np.stack(v) for k,v in rows.items()}
    target_slots = labels == info["object_names"].index(target)
    interval = (times >= onset) & (times < onset+1.5)
    windows = {}
    for name,win in (("encounter",interval),("before",(times>=onset-3)&(times<onset-1)),("whole",times>=0)):
        selected = target_slots & win[:,None]
        near = selected & (arrays["local_near"] > model.approach_floor.item())
        windows[name] = dict(target_samples=int(selected.sum()),peak_contrast=float(arrays["local_contrast"][selected].max()),
            peak_near_contrast=float(arrays["local_contrast"][near].max()) if near.any() else None,
            peak_global_contrast=float(arrays["global_contrast"][win].max()),
            peak_target_response=float(arrays["local_response"][selected].max()),
            peak_any_response=float(arrays["local_response"][win].max()),
            peak_global_response=float(arrays["global_response"][win].max()))
    arrays.update(keys=keys, times=times, slot_label=labels, moving=movement.numpy(), source=source.numpy())
    return dict(association=score,maximum_brake_reconstruction_error=brake_error,windows=windows),arrays


def replay(folder=RUN):
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    model = model_from_checkpoint(torch.load(MODELS["v27"],map_location="cpu",weights_only=True)).eval()
    model.anticipation.record_brake_sources = True
    index = read(INDEX)
    _,mixed = courses()
    priors = {c["spec"]["name"]:c["spec"]["start"][2] for c in mixed}
    outputs = {}
    series = {}
    with np.load(PACKET,allow_pickle=False) as packet:
        for case,pair in index["cases"].items():
            outputs[case] = {}
            for version,info in pair.items():
                prefix = info["prefix"]
                data = {k[len(prefix):]:packet[k] for k in packet.files if k.startswith(prefix)}
                route = "interleaved_5s3d_left" if case=="new_crossing" else "restart_5s3d_left"
                result,arrays = measure(data,info,*WINDOWS[case],priors[route],model)
                outputs[case][version] = result
                series.update({prefix+k:v for k,v in arrays.items()})
    save_json(folder/"replay.json",outputs)
    np.savez_compressed(folder/"signals.npz",**series)
    return outputs


def calibrated_replay(folder, contrast_range, approach_floor, plot_path):
    """Score the selected sensory gate on each frozen history and plot the four v21 encounters."""
    import matplotlib.pyplot as plt

    def recruitment(values, bounds):
        fraction = np.clip((values - bounds[0]) / (bounds[1] - bounds[0]), 0., 1.)
        return fraction**2 * (3. - 2. * fraction)

    figure, axes = plt.subplots(2, 2, figsize=(9.5, 5.5), sharex=True, sharey=True, layout="constrained")
    scores = {}
    cases = read(INDEX)["cases"]
    titles = ("Recovered restart at 26.2 s", "Missed restart at 22.2 s",
              "Original restart at 27.0 s", "Continuous crossing at 8.44 s")
    with np.load(folder / "signals.npz") as archive:
        for (name, (actor, marker)), title, axis in zip(WINDOWS.items(), titles, axes.flat):
            scores[name] = {}
            for version, info in cases[name].items():
                prefix = info["prefix"]
                time = archive[prefix + "times"] - marker
                window = (time >= 0.) & (time < 1.5)
                target = archive[prefix + "slot_label"] == info["object_names"].index(actor)
                contrast = archive[prefix + "local_contrast"]
                near = archive[prefix + "local_near"]
                drive = recruitment(contrast, contrast_range) * recruitment(near, (approach_floor, 2. * approach_floor))
                selected = window[:, None] & target
                hit = np.argwhere(selected & (contrast > contrast_range[0]))
                active = np.flatnonzero((selected & (drive > 0.)).any(axis=1))
                scores[name][version] = dict(peak_target_response=float(drive[selected].max()),
                    peak_any_response_full_run=float(drive.max()),
                    first_target_contrast_above_threshold_s=float(time[hit[0,0]] + marker) if len(hit) else None,
                    approach_at_first_contrast=float(near[tuple(hit[0])]) if len(hit) else None,
                    first_target_motor_gate_s=float(time[active[0]] + marker) if len(active) else None)
                if version == "v21":
                    target_present = target.any(axis=1)
                    target_contrast = np.where(target_present, np.where(target, contrast, 0.).sum(1), np.nan)
                    axis.plot(time, target_contrast, color="#00736d", lw=2., label="Target track")
                    axis.plot(time, archive[prefix + "global_contrast"][:, 0],
                              color="#b45719", lw=1.8, ls="--", label="Shared background")
            axis.axhline(contrast_range[0], color="#444951", ls=":", lw=1.2, label="Fitted local threshold")
            axis.axvline(0., color="#9da6ae", lw=1.)
            axis.set(xlim=(-2., 1.5), ylim=(-1.02, 1.02), title=title)
            axis.grid(axis="y", alpha=.17)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    figure.supxlabel("Time relative to restart or first recorded command divergence (s)")
    figure.supylabel("Motion activity above its recent background")
    figure.suptitle("Motion history on four archived v21 trajectories", weight="bold")
    figure.savefig(plot_path, dpi=165)
    plt.close(figure)
    return scores


if __name__=="__main__":
    for case,rows in replay().items():
        for version,result in rows.items():
            print(case,version,result["windows"]["encounter"],result["association"],flush=True)
