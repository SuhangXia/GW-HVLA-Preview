"""Pack calibrated RGB-D and Aloha-AgileX state into the Hi3R-VLA contract."""

import numpy as np
from hi3r_vla.robot_envs.robotwin2_utils.actions import qpos_to_dataset, dataset_to_qpos
from hi3r_vla.data.data_generation_schema.contract import DEPTH_NEAR_M, DEPTH_FAR_M

CAMERAS = {"head": "cam_head", "wrist_left": "cam_left_wrist", "wrist_right": "cam_right_wrist"}


def pack(observation, task):
    state = observation["state"]
    qpos = np.concatenate(
        [
            np.asarray(state[f"{side}_{part}_joint_state"], dtype=np.float32).reshape(-1)
            for side in ("left", "right")
            for part in ("arm", "ee")
        ]
    )
    assert qpos.shape == (14,)
    vector = qpos_to_dataset(
        qpos, np.asarray(state["left_ee_pose"]), np.asarray(state["right_ee_pose"])
    ).astype("float32")
    assert vector.shape == (28,)
    batch = {"repo_id": [task], "task": [observation["instruction"]], "observation.state": [vector]}
    for role, tag in CAMERAS.items():
        cam = observation["vision"][tag]
        color = np.asarray(cam["color"])
        depth = np.asarray(cam["depth"], dtype=np.float32).squeeze() * np.float32(0.001)
        ext = np.eye(4, dtype=np.float32)
        ext[:3] = np.asarray(cam["extrinsics_matrix"])[:3]
        intr = np.asarray(cam["intrinsic_matrix"], dtype=np.float32)
        assert (
            color.shape == (240, 320, 3) and color.dtype == np.uint8 and depth.shape == (240, 320)
        )
        assert intr.shape == (3, 3) and np.isfinite(ext).all()
        depth = np.where((depth > 0) & np.isfinite(depth), depth, 0.0).astype(
            np.float32, copy=False
        )
        batch["observation.images." + role] = [color]
        batch["observation.images." + role + "_depth"] = [depth]
        batch["observation.camera_depth_range." + role] = [
            np.array([max(0.1, DEPTH_NEAR_M), min(100.0, DEPTH_FAR_M)], np.float32)
        ]
        batch["observation.camera_intrinsics." + role] = [intr]
        batch["observation.camera_from_world." + role] = [ext]
    return batch
