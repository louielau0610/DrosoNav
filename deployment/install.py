"""Install the versioned v37 field release only after offline inference passes on the Orin."""

import argparse
from pathlib import Path
import subprocess

# Extract into a fresh directory on the target filesystem and verify before publishing.
REMOTE = """set -eu
target="$HOME/go2w_v37_region_02"
if test -e "$target"; then
    echo "Version directory already exists: $target" >&2
    exit 3
fi
stage=$(mktemp -d "$HOME/.go2w_v37.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xzf - -C "$stage"
bash "$stage/run_v37.sh" verify
mv -T "$stage" "$target"
printf 'Installed %s\\n' "$target"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", nargs="?", default="go2-wired")
    args = parser.parse_args()
    import shlex

    archive = Path(__file__).with_name("go2w_v37_region_02.tar.gz")
    with archive.open("rb") as source:
        result = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "ConnectTimeout=6",
                "-o",
                "StrictHostKeyChecking=yes",
                args.host,
                "bash -c " + shlex.quote(REMOTE),
            ],
            stdin=source,
        )
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
