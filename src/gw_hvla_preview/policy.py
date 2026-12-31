"""One stream of v11 frame-conditioned motion and frozen Hi3R-VLA actions."""

import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
import torch
from hi3r_vla.robot_envs.robotwin2_utils.actions import dataset_to_qpos
from hi3r_vla.utils import torch_utils

from .framecodec import FrameCodec
from .observations import pack
from .prims import Model, descriptor
from .residual import adjust
from .terminal import finish
from .wristguard import redirect


def load_backbone(directory: Path):
    # run_server.py lives outside the installed Python namespace. Use the
    # entry point shipped by the *same editable checkout* as torch_utils.
    script = Path(torch_utils.__file__).resolve().parents[2] / "scripts/run_server.py"
    spec = importlib.util.spec_from_file_location("_gw_hi3r_server", script)
    server = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = server
    spec.loader.exec_module(server)
    assert torch_utils.flash_attn_supported()
    torch_utils.set_seed(7)
    policy = server.Policy(server.ServerArgs(pretrained_path=str(directory), seed=7))
    assert policy.model.dtype == torch.bfloat16 and policy.model.config.num_denoise_steps == 10
    return policy


class Policy:
    """Call reset once per episode, then predict once per requested chunk."""

    def __init__(self, task: str, checkpoint: Path):
        self.task = task
        self.policy = load_backbone(checkpoint / "robotwin2")
        assert self.policy.processor.contract(task).point_frame.max_npoints == 4096
        self.model = Model(task, checkpoint / "weights")
        self.channel = FrameCodec(task, self.model.F)
        self.index = -1

    def reset(self):
        self.index += 1
        self.policy.reset()
        seed = int(np.random.SeedSequence([7, self.index]).generate_state(1)[0])
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.part = 0
        self.path_q = None

    def _plan(self, batch):
        pose, profile, transport = self.channel.transmit(descriptor(self.task, batch))
        if pose[-1] < 0.34:
            raise ValueError("low visibility")
        y, meta = self.model.plan(pose, profile=profile)
        if self.task == "handover_block":
            y, meta = redirect(self.model, pose, y, meta, batch)
        elif self.model.contact_patches is not None:
            try:
                y, patch = adjust(self.model, y, meta, batch)
                transport.update(patch)
            except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError):
                pass
        path = finish(self.task, y, pose)
        if path.shape[1:] != (14,) or not np.isfinite(path).all():
            raise ValueError("invalid motion")
        transport.update(meta)
        self.channel.packet(
            bytes.fromhex(transport["payload"]), transport.get("refinement_codes", [])
        )
        return path

    def predict(self, observation):
        batch = pack(observation, self.task)
        if self.part == 0:
            try:
                self.path_q = self._plan(batch)
            except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError):
                self.path_q = None
        i = self.part * 16
        if self.path_q is not None and i < len(self.path_q):
            indices = np.minimum(len(self.path_q) - 1, np.arange(i, i + 16))
            actions = self.path_q[indices].astype("float32")
        else:
            y = self.policy.get_action(batch, options={"action_noise_mode": "stream"})
            action = np.asarray(y["action"][0], dtype=np.float32)
            assert action.shape == (32, 28) and np.isfinite(action).all()
            actions = dataset_to_qpos(action[:16]).astype("float32")
        assert actions.shape == (16, 14) and np.isfinite(actions).all()
        self.part += 1
        return actions
