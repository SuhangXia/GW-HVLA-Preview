"""Convert public Hi3R-VLA RoboTwin2 clean training demos to the compact fit input.

Run with PYTHONPATH including the pinned Hi3R checkout. The public training
archive must already be extracted under INPUT/TASK/{data,videos}. Never reads
test scenes, instance IDs, masks, success flags, random seeds, or instructions.
"""

from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from hi3r_vla.data.codecs.depth_video import decode_depth_frame, DepthEncoding
import json


def rgb0(p):
    import av

    with av.open(str(p)) as reader:
        return next(reader.decode(video=0)).to_ndarray(format="rgb24")


def sample(root, i):
    tag = "episode_%06d" % i
    f = root / "data/chunk-000" / (tag + ".parquet")
    cols = [
        "action",
        "observation.state",
        "observation.camera_intrinsics.head",
        "observation.camera_from_world.head",
    ]
    d = pq.read_table(f, columns=cols)
    video = root / "videos/chunk-000"
    rgb = rgb0(video / "observation.images.head" / (tag + ".mp4"))
    path = next((video / "observation.images.head_depth").glob(tag + ".*"))
    info = json.loads((root / "meta/info.json").read_text())["features"][
        "observation.images.head_depth"
    ]["info"]
    enc = DepthEncoding(
        **{k: info["video." + k] for k in ["depth_min", "depth_max", "shift", "use_log"]}
    )
    depth = decode_depth_frame(path, 0, output_unit="mm", encoding=enc)
    a, s = (np.asarray(d[name].to_pylist(), dtype=np.float32) for name in cols[:2])
    K = np.asarray(d[cols[2]][0].as_py(), dtype=np.float32).reshape(3, 3)
    E = np.asarray(d[cols[3]][0].as_py(), dtype=np.float32).reshape(4, 4)
    assert (
        a.shape == s.shape
        and a.shape[1] == 28
        and rgb.shape == (240, 320, 3)
        and depth.shape == (240, 320)
    )
    return dict(rgb=rgb, depth=depth, K=K, E=E, **{"a" + str(i): a, "s" + str(i): s})


def make(root, task, dest):
    dest.mkdir(parents=True, exist_ok=True)
    p = dest / (task + ".npz")
    if p.exists():
        raise FileExistsError(str(p))
    out = {k: [] for k in ["rgb", "depth", "K", "E"]}
    for i in range(50):
        for k, v in sample(root / task, i).items():
            if k in out:
                out[k].append(v)
            else:
                out[k] = v
    np.savez_compressed(p, **out)
    print(task, "50 train demos", flush=True)
