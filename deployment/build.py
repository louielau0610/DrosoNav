"""Build the host Python 3.8 release for the Go2-W Orin."""

import argparse
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "channel_competition": (
        "__init__",
        "bio_navigation",
        "spatial_navigation",
        "fly_navigation",
        "object_motion",
        "crossing_choice",
        "passage_intent",
        "wall_retention",
        "wall_entry",
        "passage_recovery",
        "region_readout",
        "go2w_route",
        "go2w_shadow",
        "go2w_field_verify",
    ),
    "common": ("__init__", "go2w_capture", "go2w_input_check", "go2w_mid360", "go2w_route_drive"),
    "common/go2": ("__init__", "localization", "dynamic_sensing", "geometry"),
}


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "go2w_v37_region_02.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for package, modules in MODULES.items():
            for module in modules:
                member = Path(package) / (module + ".py")
                bundle.add(ROOT / member, arcname=member.as_posix())
        for checkpoint in ("v37.pt", "region_readout.pt"):
            weights = f"channel_competition/models/{checkpoint}"
            bundle.add(ROOT / weights, arcname=weights)
        bundle.add(ROOT / "common/go2w_v37.sh", arcname="run_v37.sh")
        bundle.add(ROOT / "deployment/first_trial", arcname="first_trial")
    shutil.copy2(ROOT / "deployment/install.py", output / "install.py")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/go2w-v37")
    print(build(parser.parse_args().output))
