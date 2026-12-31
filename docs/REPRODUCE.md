# Reproducing GW-HVLA-Preview

[Suhang Xia](https://github.com/SuhangXia) and [Zehong Li](https://github.com/zehong-li) contributed equally as co-first authors.

## Versions and workspace

| Component | Reference |
| --- | --- |
| RoboTwin driver | [`11702113eb0ef07d57222e2de88770d020b925c5`](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) |
| XPolicyLab client and server in the author run | [`e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) |
| Base of the new adapter | [`f5b3c9ced3961ead0308a982fe72f70bad6d33b8`](https://github.com/XPolicyLab/XPolicyLab/tree/f5b3c9ced3961ead0308a982fe72f70bad6d33b8) |
| GW-HVLA-Preview v11 dictionaries | [`97e48ca537170a1cdfe48506c350413c0f3049d8`](https://huggingface.co/SuhangXia/GW-HVLA-Preview/tree/97e48ca537170a1cdfe48506c350413c0f3049d8) |
| Hi3R-VLA source | [`43cab20edd99557c4630186e9ac691e46a3da363`](https://github.com/cshizhe/Hi3R-VLA/tree/43cab20edd99557c4630186e9ac691e46a3da363) |
| Base checkpoint | [`9b841a0d88a44d9ce64c5b94399590432d0bcedc`](https://huggingface.co/cshizhe/hi3r_vla/tree/9b841a0d88a44d9ce64c5b94399590432d0bcedc/robotwin2) |
| Dataset | [`8db2b3db3c44b748a728f202b73cc305c74c657a`](https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data/tree/8db2b3db3c44b748a728f202b73cc305c74c657a/robotwin2) |
| Evaluated policy | Frozen v11, `frames` variant. Frozen source-manifest SHA-256 `f882a61afbf08ed39b8a3dbb0bba9e2073d89376b4fe311063c3d953104ba732`. This identifies the historical manifest, not a Git commit. |

Prepare the [RoboTwin simulation environment and assets](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) in a dedicated environment. Use the [GW-HVLA-Preview adapter branch](https://github.com/SuhangXia/XPolicyLab/tree/policy/gw-hvla-preview/policy/GW_HVLA_Preview) for the XPolicyLab checkout under the benchmark root.

```text
workspace/
  GW-HVLA-Preview/                  # core checkout
  RoboTwin/
    assets/embodiments/aloha-agilex/
    env_cfg/
    envs/
    scripts/eval_policy_xpolicylab.py
    XPolicyLab/policy/GW_HVLA_Preview/
```

The renderer needs RTX support. The original runs used RTX 4090 D, SAPIEN 3.0.0b1, mplib 0.2.1, cuRobo d64c4b0, Warp 1.12.0 and a separate simulation PyTorch 2.4.1 CUDA 12.1 environment. The policy side used Python 3.10, PyTorch 2.7.0 CUDA 12.6, FlashAttention 2.8.3, BF16, NumPy 1.26.4, SciPy 1.15.3, Transformers 5.5.4, spconv-cu120 2.3.6 and torch-scatter 2.1.2 for PyTorch 2.7 / CUDA 12.6. Use the matching PyTorch C++ ABI when building FlashAttention.

## Set up the evaluation checkpoint

Follow [Installation](../README.md#installation) in the main checkout. Install the XPolicyLab dependencies in both environments. In this example `robotwin` is the provisioned simulator environment and `gw-hvla` is the policy environment. Start in `workspace/`.

```bash
conda run -n robotwin python -m pip install -e RoboTwin/XPolicyLab
conda activate gw-hvla
cd RoboTwin/XPolicyLab/policy/GW_HVLA_Preview
bash install.sh ../../../../GW-HVLA-Preview
bash download.sh --revision 97e48ca537170a1cdfe48506c350413c0f3049d8
bash download.sh --verify
```

The adapter downloads 50 dictionaries from [Hugging Face](https://huggingface.co/SuhangXia/GW-HVLA-Preview) and six files from the original Hi3R-VLA release into `checkpoints/gw-hvla-v11/` under the adapter directory. The folder contains `weights/<task>.npz` and `robotwin2/{model.safetensors,config.json,processor_config.json,siglip_tokenizer/}`. If you already assembled the checkpoint in the main project, you can skip both `download.sh` commands and pass its absolute path as the third argument to `eval.sh`. Use the same checkpoint for all tasks.

## Run one task

From the adapter directory, choose the appropriate device identifiers and environments. On a scheduler use the assigned visible device. This example uses one local GPU shared by both processes.

```bash
args=(RoboTwin lift_pot gw-hvla-v11 aloha_agilex joint 0 0 0 gw-hvla robotwin)
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=0 bash eval.sh "${args[@]}"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh "${args[@]}"

options="$(mktemp)"
printf '%s\n' --task_config demo_clean --test_num 1 > "$options"
EVAL_ENV_TYPE=sim ROBOTWIN_EVAL_ARGS_FILE="$options" bash eval.sh "${args[@]}"
```

The debug client uses synthetic observations. The adapter subsamples its 640 × 480 placeholders, uses a synthetic depth plane at 2,250 mm because TestEnv supplies all-zero depth and rescales intrinsics. It uses the normal model and joint outputs. Treat debug as a transport and action-schema check. The simulator uses its native RGB-D arrays directly.

## Historical evaluation recipe

The frozen launcher started a policy process, followed by an instrumented serial client per group. The following normalized command records the old entry points for provenance. These internal orchestration files are excluded from the release. Each group descriptor specified `version=v11`, `variant=frames`, `purpose=benchmark`, one task and condition, `n=100` and `seed=0`.

```bash
python3 -B -u e2/v11/launcher.py efall11 "$GROUP_INDEX"
# The launcher spawned the policy and the serial client in their own environments.
python -B -u e2/v11/policy2.py "$GROUP_DIR"
python -B -u e2/v11/client.py "$GROUP_DIR"
```

For the new adapter the equivalent evaluation unit is one fresh server per task and condition. The command below describes a complete run. It starts 100 groups and is unnecessary for a smoke check. Use the official task configs without overriding instruction type. The RGB-D wrapper creates a temporary config directory, enables depth and disables video, then calls the official serial driver with expert screening and 30 Hz. It leaves eligibility, success checks and episode limits to RoboTwin. The official driver owns the simulation loop. The debug client uses the standard XPolicyLab deployment loop.

```bash
options="$(mktemp)"
while IFS= read -r task; do
  for condition in demo_clean demo_randomized; do
    printf '%s\n' --task_config "$condition" --test_num 100 > "$options"
    EVAL_ENV_TYPE=sim ROBOTWIN_EVAL_ARGS_FILE="$options" \
      bash eval.sh RoboTwin "$task" gw-hvla-v11 aloha_agilex joint 0 0 0 gw-hvla robotwin
  done
done < <(python -c 'from gw_hvla_preview.family_dispatch import names; print(*names(), sep="\n")')
```

## Data and action contract

- The [50 archive checksums](../src/gw_hvla_preview/datasets.json) cover the upstream LeRobot v2.1 export. Use `python -m gw_hvla_preview.prepare data/clean --archives "$ARCHIVE_ROOT"` for a local mirror with `robotwin2/<task>.tar.gz`. The extractor reads the first head RGB and depth frames, intrinsics, world-to-camera transforms and 28-dimensional state/action columns. It uses PyAV RGB24 and the upstream depth-video metadata. These video streams are separate from XPolicyLab image-bit trajectories.
- The controller converts runtime depth in millimetres to metres. It uses the original Hi3R-VLA processor, including the checkpoint's state/action normalization and 4,096-point contract. There is no additional adapter standardization. The head and wrist color images stay RGB.
- For each arm, joint targets contain six joints and one gripper target. The left arm precedes the right arm. The policy maps observations to the upstream 28-dimensional representation and maps its 32-step prediction back to 16 joint steps. The shared XPolicyLab schema names the four action fields.
- A reset clears the plan and recurrent policy state and advances the local episode index starting at zero. The sampler seeds Python, NumPy and PyTorch with `int(np.random.SeedSequence([7, index]).generate_state(1)[0])`. It uses streamed action noise and ten denoising steps.
- For the scoring convention, exclusions, prior exposure and serial-wrapper differences see [the report](TECHNICAL_REPORT.md). The new packaging and the newer XPolicyLab transport require an independent reproduction before assigning a new score.
