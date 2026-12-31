# GW-HVLA-Preview

**GewuAI** · RoboTwin 2.0 · Aloha-AgileX · RGB-D · joint control

[**Hugging Face weights**](https://huggingface.co/SuhangXia/GW-HVLA-Preview) · [Technical report](docs/TECHNICAL_REPORT.md) · [Results by task](results/RESULTS.csv) · [Reproduction](docs/REPRODUCE.md) · [XPolicyLab adapter](https://github.com/SuhangXia/XPolicyLab/tree/policy/gw-hvla-preview/policy/GW_HVLA_Preview)

<p>
  <a href="https://github.com/SuhangXia"><img src="https://avatars.githubusercontent.com/u/153343006?s=96" width="40" height="40" alt="Suhang Xia"></a>
  <a href="https://github.com/zehong-li"><img src="https://avatars.githubusercontent.com/u/157207302?s=96" width="40" height="40" alt="Zehong Li"></a>
</p>

[Suhang Xia](https://github.com/SuhangXia) and [Zehong Li](https://github.com/zehong-li) contributed equally as co-first authors.

GW-HVLA-Preview uses calibrated RGB-D to fit demonstrated motions to the current scene. The configured task selects a motion dictionary and a geometric estimator. The controller adapts a trajectory to the estimated contact frames, solves for joint targets and executes 16 steps at a time. A shared, frozen [Hi3R-VLA](https://github.com/cshizhe/Hi3R-VLA/tree/43cab20edd99557c4630186e9ac691e46a3da363) policy takes over when planning fails or the trajectory runs out.

## Author evaluation

| Evaluation | Successful trials | Rate |
| --- | ---: | ---: |
| Clean → Clean | 4,761 / 5,000 | 95.22% |
| Clean → Randomized | 4,625 / 5,000 | 92.50% |
| **Overall** | **9,386 / 10,000** | **93.86%** |

The rates come from a frozen v11 run of the serial RoboTwin driver. We report the 100 complete groups with final job receipts. Nine groups were rerun in full after cancellation. Taking the earliest complete result in each group yields **93.81%**. The [rerun table](results/RERUNS.csv) identifies every replacement. This evaluation predates the adapter in this release. Official verification and the leaderboard category are pending.

## Installation

Use a Linux machine with an NVIDIA RTX GPU. The reference setup uses Python 3.10, CUDA 12.6, PyTorch 2.7.0, BF16 and FlashAttention 2.8.3. Install the matching CUDA toolkit and a compiler first. Keep the RoboTwin simulation environment separate. From this repository root, with [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) and its assets in a sibling directory, run

```bash
conda create -n gw-hvla python=3.10 ffmpeg=6 -c conda-forge -y
conda activate gw-hvla
bash install.sh
export ROBOTWIN2_SRC="$(cd ../RoboTwin && pwd)"
```

The installer uses the pinned Hi3R-VLA editable checkout, including its original `scripts/run_server.py`. Keep that checkout in place. The RoboTwin checkout supplies the Aloha-AgileX URDF and configuration. Its simulator, assets and the separate XPolicyLab adapter are needed for closed-loop evaluation. See the [environment layout](docs/REPRODUCE.md).

## Assemble the evaluation checkpoint

The [public v11 release on Hugging Face](https://huggingface.co/SuhangXia/GW-HVLA-Preview/tree/97e48ca537170a1cdfe48506c350413c0f3049d8) contains the 50 task-specific motion dictionaries used in our evaluation. Run the following commands from the repository root to download them and fetch the frozen backbone, processor and tokenizer directly from [Hi3R-VLA](https://huggingface.co/cshizhe/hi3r_vla/tree/9b841a0d88a44d9ce64c5b94399590432d0bcedc/robotwin2).

```bash
python -m gw_hvla_preview.assets checkpoints/gw-hvla-v11 --revision 97e48ca537170a1cdfe48506c350413c0f3049d8
python -m gw_hvla_preview.assets checkpoints/gw-hvla-v11 --verify
```

The second command verifies all 50 dictionaries and six upstream files against the [v11 SHA-256 manifest](src/gw_hvla_preview/gw_config.json). If you already downloaded the dictionaries, replace `--revision …` with `--bundle /path/to/bundle`, pointing to the directory that contains `weights/`.

## Post-training

We use the [LeRobot v2.1 RGB-D export](https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data/tree/8db2b3db3c44b748a728f202b73cc305c74c657a/robotwin2) of clean RoboTwin demonstrations. The fitting stage builds geometric motion dictionaries and calibrates contact corrections on CPU. Hi3R-VLA remains frozen throughout.

```bash
python -m gw_hvla_preview.prepare data/clean
python -m gw_hvla_preview.train data/clean checkpoints/refit
python -m gw_hvla_preview.assets checkpoints/refit --base-only
```

Use a fresh data directory and keep `checkpoints/refit` separate from `checkpoints/gw-hvla-v11`. The [training exclusions](results/FIT_EXCLUSIONS.csv) explain why 2,488 of the 2,500 input demonstrations appear in the fitted dictionaries.

## Inference

```python
from pathlib import Path
from gw_hvla_preview.policy import Policy

policy = Policy("lift_pot", Path("checkpoints/gw-hvla-v11"))
policy.reset()  # once at the beginning of each episode
# observation is a decoded RGB-D observation from the RoboTwin XPolicyLab client.
joint_chunk = policy.predict(observation)  # float32, 16 steps by 14 joint/gripper targets
```

For an end-to-end command see [Run one task](docs/REPRODUCE.md#run-one-task). The adapter converts the returned vectors to XPolicyLab action dictionaries. It contains no second copy of the model.

## Citation and availability

**Technical contact** · [Suhang Xia](https://github.com/SuhangXia) · [xiasuhang.leo@foxmail.com](mailto:xiasuhang.leo@foxmail.com)

See the [technical report](docs/TECHNICAL_REPORT.md) for the evaluation protocol and [CITATION.cff](CITATION.cff) for the software citation.

## License

GW-HVLA-Preview's original code and documentation are licensed under [Apache-2.0](LICENSE). GewuAI licenses its original contributions to the [motion dictionaries](https://huggingface.co/SuhangXia/GW-HVLA-Preview) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream data, model and simulator retain their [own terms](THIRD_PARTY.md).
