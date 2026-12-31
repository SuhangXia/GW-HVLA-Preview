# GW-HVLA-Preview for RoboTwin 2.0

**GewuAI · Technical report**

[Suhang Xia](https://github.com/SuhangXia) and [Zehong Li](https://github.com/zehong-li) contributed equally as co-first authors.

Frozen system v11 · Author evaluation · Verification pending

## Summary

We evaluated a task-conditioned controller on 50 Aloha-AgileX manipulation tasks under the clean and randomized conditions. It combines calibrated contact geometry, compact demonstration dictionaries, kinematic trajectory adaptation and a frozen vision-language-action policy. The 100 groups with complete job receipts yield **93.86%**. A sensitivity analysis that keeps the earliest complete result for each group yields **93.81%**. These are two reconstructions of the same experiment.

## What the controller observes

The policy receives the configured task name, an instruction, joint and gripper states, end-effector poses, and RGB-D images from the head and two wrists with camera calibration. A task selects its own dictionary and geometric procedure. Selected branches use the instruction, including arm selection. A first-frame plan can execute many steps without using later observations to replan. Language grounding and closed-loop correction therefore vary by branch.

We convert depth from millimetres to metres and back-project it using camera intrinsics and world-to-camera extrinsics. No ground-truth object poses, segmentation masks, expert trajectories, success labels or evaluation seed enter the action function. The benchmark performs its own eligibility check. The policy receives an episode reset, with its own sequential index used for stochastic sampling.

## Post-training and inference

1. **Demonstrations.** For each task we use 50 clean demonstrations from the [Hi3R-VLA RoboTwin RGB-D export](https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data/tree/8db2b3db3c44b748a728f202b73cc305c74c657a/robotwin2). The export re-renders demonstrations with calibrated depth. All 50 archive hashes correspond to the pinned dataset revision. We retain the first head RGB-D frame, its calibration, the state sequence and the target actions. Preprocessing uses no evaluation rollouts.
2. **Fitting.** We extract task-specific geometry and interaction events, fit a joint-space representation with piecewise linear breakpoints and quantize the trajectories. The 50 banks contain 2,488 entries. [Twelve examples](../results/FIT_EXCLUSIONS.csv) could not supply consistent contact geometry, including occluded surfaces and ambiguous interactions. The mouse grasp alignment uses 18 regression coefficients fitted to clean data. Leave-one-demonstration-out checks select contact residuals for `dump_bin_bigbin`, `move_stapler_pad` and `place_object_scale`. The [per-task manifest](../results/DICTIONARIES.csv) records the exact files.
3. **Planning.** The initial frame supplies a support plane, object geometry and contact frames. Descriptors are quantized before motion retrieval. The planner scores demonstration candidates, adapts positions and rotations and applies inverse kinematics. The v11 implementation includes task-dependent rules for symmetry, motion composition, wrist clearance and terminal motions. It is sensitive to object visibility, the camera model and the embodiment.
4. **Action generation.** When the initial plan is unavailable or visibility is below the frozen 0.34 gate, the [unmodified Hi3R-VLA checkpoint](https://huggingface.co/cshizhe/hi3r_vla/tree/9b841a0d88a44d9ce64c5b94399590432d0bcedc/robotwin2) supplies actions. The same policy continues after the planned sequence runs out. Planned chunks are padded at the final target. Neural chunks use the first 16 of 32 predicted steps. We did not perform additional neural fine-tuning.

All 50 tasks share one frozen Hi3R-VLA backbone. Each task has its own fitted motion dictionary and geometric rules. Both the planner and the shared backbone use calibrated RGB-D observations.

## Evaluation protocol and deviations

| Item | Frozen run |
| --- | --- |
| Benchmark | [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5), Aloha-AgileX, 30 Hz, joint targets |
| Driver | [Official serial evaluator](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/eval_policy_xpolicylab.py) called through an author wrapper |
| Transport | [XPolicyLab WebSocket code](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws), one policy stream per task and condition |
| Inputs | Three 320 × 240 RGB-D views with calibration, joint and gripper state, end-effector poses and instruction |
| Configuration | `demo_clean` with seen instructions and `demo_randomized` with unseen instructions. Expert eligibility check enabled. Video off, depth on. |
| Seeds | Driver seed 0, candidate sequence starting at 100000 for each group. Inference seed 7 and an independent episode-indexed stream. |
| Coverage | 100 eligible trials per task per condition. 10,000 unique task, condition and seed triples in the primary set. |

We compared the driver and WebSocket sources to the cited revisions. The historical environment was a staged checkout. Its client enabled depth and disabled video, recorded timing and trial outcomes, and redirected result storage. Two local scene-construction changes bound rendering to the allocated device. We did not identify changes to eligibility, step limits or success predicates. Equivalence to a fresh installation has not been established.

The candidate ranges contain 5,226 skipped seeds before policy evaluation. The available summaries identify 1,898 instability events and seven expert exceptions. The remaining exclusions are not classified individually here. The 614 failures in the counted trials reached their step limit. [Group records](../results/GROUPS.csv) give the per-group candidate gaps, counts and ordered outcome digests. Each digest covers UTF-8 lines of `seed,success` followed by LF in evaluation order, with success represented as 0 or 1.

An earlier development evaluation used overlapping benchmark cases. We found 2,449 matching task, condition and seed triples across 15 tasks in the older v5 records. The current counts contain only v11. Prior exposure limits interpretation as an unseen test.

## Results and reruns

| Evaluation | Successful trials | Rate |
| --- | ---: | ---: |
| Clean → Clean | 4,761 / 5,000 | 95.22% |
| Clean → Randomized | 4,625 / 5,000 | 92.50% |
| **Overall** | **9,386 / 10,000** | **93.86%** |

Each rate uses pooled integer counts before rounding. All groups have equal size, so the primary average is (4,761 + 4,625) / 10,000. [Task table](../results/RESULTS.csv) · [Group table](../results/GROUPS.csv) · [All nine reruns](../results/RERUNS.csv)

Cancellations left nine original jobs without their final completion record. Their replacements each reran the full 100-trial group. Two original attempts recorded zero trials and one recorded five. Six had already written complete native scores. Four of those six produced unchanged counts and two changed under different eligible seed sets.

| Randomized task | First complete | Replacement | Shared seeds |
| --- | ---: | ---: | ---: |
| `handover_mic` | 92/100 | 96/100 | 92 |
| `beat_block_hammer` | 96/100 | 97/100 | 86 |

Retaining every earliest complete group gives 4,761 clean and 4,620 randomized successes, or **9,381/10,000 (93.81%)**. The primary rule uses the complete final job receipts throughout. Neither rule selects individual episodes across attempts. The two totals must never be pooled.

## Observed execution paths

| Path during the trial | Trials | Successes |
| --- | ---: | ---: |
| Geometric plan through termination | 8,686 | 8,686 |
| Geometric plan followed by Hi3R-VLA | 1,072 | 586 |
| Hi3R-VLA from the first request | 242 | 114 |

The 144,037 action requests comprised 123,645 planned chunks, 14,797 continuation chunks and 5,595 fallback chunks. Successful early termination can prevent the continuation branch from running. These counts describe the observed paths and cannot estimate an ablation of Hi3R-VLA.

## Reproduction scope

The [reproduction guide](REPRODUCE.md) identifies the original frozen inputs and the new adapter base. The table above comes from the historical author run. Small interface checks or individual simulator episodes cannot establish a new 50-task result. GPU kernels, rendering, simulator stability and seed eligibility can affect reproduction. The system is designed for this simulated embodiment and has no real-robot validation.

**Technical contact** · [Suhang Xia](https://github.com/SuhangXia) · [xiasuhang.leo@foxmail.com](mailto:xiasuhang.leo@foxmail.com)
