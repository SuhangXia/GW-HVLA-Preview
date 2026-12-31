"""Read only the initial head RGB-D, calibration, state and action tracks."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from .assets import fetch, verify, HERE
from .extract import make
from .family_dispatch import names


def unpack(path, task, root):
    need = {"meta/info.json"}
    for i in range(50):
        tag = f"episode_{i:06d}"
        need.add(f"data/chunk-000/{tag}.parquet")
        for view in ("head", "head_depth"):
            need.add(f"videos/chunk-000/observation.images.{view}/{tag}.mp4")
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            key = member.name
            while key.startswith("./"):
                key = key[2:]
            key = key.removeprefix(task + "/")
            if key not in need:
                continue
            out = root / task / key
            out.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(member) as source, out.open("wb") as target:
                shutil.copyfileobj(source, target)
            need.remove(key)
    if need:
        raise ValueError(f"Missing files for {task}: {sorted(need)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--archives", type=Path, help="Local directory containing robotwin2/<task>.tar.gz"
    )
    args = parser.parse_args()
    dataset = json.loads((HERE / "datasets.json").read_text())
    for task in names():
        key = f"robotwin2/{task}.tar.gz"
        archive = (
            args.archives / key
            if args.archives
            else fetch(
                dataset["repo"], dataset["revision"], key, args.destination / "archives", "dataset"
            )
        )
        verify(archive, dataset["sha256"][key])
        with TemporaryDirectory() as tmp:
            unpack(archive, task, Path(tmp))
            make(Path(tmp), task, args.destination)


if __name__ == "__main__":
    main()
