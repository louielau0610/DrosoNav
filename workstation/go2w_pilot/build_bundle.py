"""Build the stationary XT-16 package from the release checkpoint and field preflight assets."""

import argparse
import io
import json
from pathlib import Path
import tarfile

from channel_competition.flynav_core import load_core
from channel_competition.policy_runtime import export_traced_policy


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TAG = "drosonav-v2_2-blind300-final-2026-11-29"
WEIGHT = "flynav_core_v2_s101.pt"
POLICY_WHEELS = ("torch", "numpy", "filelock", "fsspec", "jinja2", "markupsafe",
                 "mpmath", "networkx", "sympy", "typing_extensions")


def build(preflight, weight, output, checked_runtime=None):
    model, training = load_core(weight)
    budget = model.budget()
    if (weight.name, training["seed"], model.config.dynamic_v2, budget["deployment_parameters"],
        budget["dynamic_scalars"]) != (WEIGHT, 101, True, 912, 81):
        raise ValueError("Expected the locked 912-parameter s101 model")
    lock = dict(release=TAG, checkpoint=WEIGHT, training_seed=101, intent_seed=0, dynamic_v2=True,
                deployment_parameters=912, dynamic_scalars=81, profile="field-flynav-core",
                runtime_backend="torchscript", runtime_threads=1, lidar="PandarXT-16",
                consecutive_trials="Include every formal start and retain all failure outcomes.")
    sources = {
        "channel_competition": ("__init__", "flynav_core", "bio_navigation", "fly_navigation", "spatial_navigation",
                                "object_motion", "go2w_shadow", "go2w_route", "go2w_doorway", "region_readout", "policy_runtime"),
        "common": ("__init__", "go2w_capture", "go2w_input_check", "go2w_mid360", "go2w_route_drive"),
        "common/go2": ("__init__", "geometry", "dynamic_sensing", "localization"),
    }
    files = {f"{folder}/{name}.py": ROOT / folder / f"{name}.py" for folder, names in sources.items() for name in names}
    files["channel_competition/models/flynav_core/" + WEIGHT] = weight
    for name in ("doorway_replay.py", "xt16_static_capture.py"):
        files["workstation/go2w_pilot/" + name] = HERE / name
    for name in ("xt16_odometry.py", "xt16_registration.py", "imu_ring.py", "xt16_static_capture.py",
                 "phase1_static.sh", "check_backend.py", "trial_ledger.py", "README.md"):
        files[name] = HERE / name
    for name in ("hesai.foxy.yaml", "xt16.fastdds.xml"):
        files[name] = preflight / name
    for name in POLICY_WHEELS:
        wheel, = (preflight / "wheels").glob(f"{name}-*.whl")
        files["wheels/policy39/" + wheel.name] = wheel
    for wheel in sorted((preflight / "kiss38").glob("*.whl")):
        files["wheels/kiss38/" + wheel.name] = wheel
    if not any(name.startswith("wheels/kiss38/kiss_icp-") for name in files):
        raise FileNotFoundError("Missing onboard KISS-ICP wheel set")
    # Keep a short untouched historic capture for an Orin-side offline import/inference check.
    with (ROOT / "deployment/first_trial/frames.jsonl").open("rb") as capture:
        sample = b"".join(capture.readline() for _ in range(32))
    output.mkdir(parents=True, exist_ok=True)
    if checked_runtime is None:
        checked_runtime = output / "flynav_core_v2_s101.ts"
        export_traced_policy(model, checked_runtime)
    files["flynav_core_v2_s101.ts"] = checked_runtime
    lock_data = (json.dumps(lock, indent=2) + "\n").encode()
    (output / "MODEL_LOCK.json").write_bytes(lock_data)
    with tarfile.open(output / "go2w_drosonav_912_xt16.tar.gz", "w:gz", compresslevel=1) as bundle:
        for name, path in files.items():
            bundle.add(path, arcname=name, recursive=False)
        for name, data in (("MODEL_LOCK.json", lock_data), ("sample_mid360.jsonl", sample)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checked-runtime", type=Path, help="Use the exact TorchScript graph qualified on the two field captures")
    args = parser.parse_args()
    build(args.preflight, args.checkpoint, args.output, args.checked_runtime)
