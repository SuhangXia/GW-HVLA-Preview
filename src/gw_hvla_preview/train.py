"""Rebuild the clean demonstration dictionaries and contact calibration on CPU."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import checkpatch, residual
from .assets import CONFIG, verify
from .family_dispatch import names
from .portable_refine import _COEF, _learn, _regression, _rows
from .prims import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    os.environ["GW_TRAIN_DATA"] = str(args.data.resolve())
    robot = Path(os.environ["ROBOTWIN2_SRC"]) / "assets/embodiments/aloha-agilex"
    for file, digest in CONFIG["robot_sha256"].items():
        verify(robot / file, digest)
    # The frozen edge estimator uses the published rounded regression.
    with np.load(args.data / "place_mouse_pad.npz") as data:
        fitted = _regression(*_learn(_rows(data)))
    assert np.allclose(fitted, _COEF, rtol=0.0, atol=1e-8)
    folder = args.checkpoint / "weights"
    metrics = args.data / "calibration"
    folder.mkdir(parents=True)
    metrics.mkdir(parents=True)
    tasks = names()
    for task in tasks:
        checkpatch.measure(task, metrics)
        fit(task, folder)
        with (
            np.load(folder / (task + ".npz")) as bank,
            np.load(metrics / (task + ".npz")) as calibrated,
        ):
            assert all(np.array_equal(bank[k], calibrated[k]) for k in ("F", "train_id"))
    report = residual.choose_all(tasks, folder, metrics)
    print("Calibrated contact corrections", [t for t in tasks if report[t]["enabled"]])


if __name__ == "__main__":
    main()
