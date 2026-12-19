#!/usr/bin/env python3
"""Run same-state reachable-donor Cosmos 3 branches in public RoboLab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2  # Must precede Isaac Lab imports.
import numpy as np
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--task", default="BananaInBowlTask")
parser.add_argument("--remote-host", default="localhost")
parser.add_argument("--remote-port", type=int, default=8001)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--recorded-hdf5", type=Path, required=True)
parser.add_argument("--branch-seeds", type=int, nargs="+", default=[211, 223, 227, 229])
parser.add_argument("--frozen-recipient-seed", type=int)
parser.add_argument("--frozen-donor-seed", type=int)
parser.add_argument("--natural-control-seed", type=int)
parser.add_argument("--gaussian-seed", type=int, default=1223)
parser.add_argument("--branch-step", type=int, default=0)
parser.add_argument("--study-id")
parser.add_argument(
    "--target-object-name",
    help="RoboLab rigid-object key used for target-object endpoint separation.",
)
parser.add_argument("--fixed-current-video", type=Path)
parser.add_argument("--timing-sweep", action="store_true")
parser.add_argument(
    "--attention-mediation-layers",
    type=int,
    nargs="+",
    help="Add direct-action and total-nonfuture attention mediation conditions.",
)
parser.add_argument(
    "--attention-kv-patch-layers",
    type=int,
    nargs="+",
    help=(
        "Record self-future K/V and add token-count-preserving selected-layer "
        "and all-layer content-patch conditions."
    ),
)
parser.add_argument(
    "--factorize-selected-donor",
    action="store_true",
    help="Render robot/object visibility masks and transplant each content factor separately.",
)
parser.add_argument(
    "--factorization-object-prim",
    help="Absolute USD path of the task object, required with --factorize-selected-donor.",
)
parser.add_argument("--factorization-mask-threshold", type=int, default=8)
parser.add_argument("--factorization-mask-dilation", type=int, default=2)
parser.add_argument(
    "--multi-donor",
    action="store_true",
    help="Transplant every non-recipient native future and audit donor identification.",
)
parser.add_argument(
    "--mechanism-suite",
    action="store_true",
    help=(
        "Add all-pair donor identification, single-call state insertion, "
        "interpolation, scrambled/reversed and foreign futures, an executed "
        "natural control, and layer-group, key/value-component, and "
        "natural-run K/V patches. Only a fixed subset is physically executed."
    ),
)
parser.add_argument(
    "--foreign-donor-video",
    type=Path,
    help="Executed native video from another saved state of the same task (shuffled control).",
)
parser.add_argument(
    "--future-selection",
    action="store_true",
    help=(
        "Rank every branch seed's predicted future by latent distance to a goal "
        "image (the recorded successful episode's near-final frame), insert the "
        "best and worst futures into other seeds' runs, and roll every first "
        "chunk to task termination under shared continuation seeds."
    ),
)
parser.add_argument("--continuation-seeds", type=int, nargs="+", default=[911, 919])
parser.add_argument(
    "--view-factorization",
    action="store_true",
    help=(
        "Cross the wrist-camera tile (top 360 rows) and the two exterior-camera "
        "tiles (bottom 180 rows) of the executed recipient and donor videos."
    ),
)
parser.add_argument("--selection-recipients", type=int, default=3)
parser.add_argument("--selection-max-steps", type=int, default=900)
parser.add_argument("--prospective-capability", action="store_true")
parser.add_argument("--capability-task-id", type=int, default=0)
parser.add_argument("--capability-recipient-seed", type=int, default=829)
parser.add_argument("--capability-deadline-unix", type=float, default=float("inf"))
parser.add_argument("--capability-smoke", action="store_true")
parser.add_argument(
    "--native-screen-only",
    action="store_true",
    help=(
        "Stop after native branch collection, exact replay auditing, and the "
        "outcome-independent maximum-endpoint-separation donor selection."
    ),
)
parser.add_argument(
    "--restore-strategy",
    choices=("replay", "snapshot", "fresh_replay"),
    default="fresh_replay",
    help=(
        "How to recover the audited branch point before each condition. "
        "'snapshot' restores the exact saved RoboLab scene state; 'replay' "
        "reruns the recorded prefix after a full environment reset; "
        "'fresh_replay' recreates the environment and validates the recorded "
        "prefix before every condition."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args, _unknown = parser.parse_known_args()
args.enable_cameras = True
args.save_videos = False
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch  # noqa: E402

from policies.cosmos3.client import Cosmos3Client  # noqa: E402
from robolab.constants import set_output_dir  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.replay.scene_state import restore_recorded_initial_state  # noqa: E402
from robolab.core.replay.scene_state import StateValidator  # noqa: E402
from robolab.core.utils.file_utils import load_hdf5_episode_data  # noqa: E402
from robolab.core.world.world_state import get_world  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402
from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT_HEAD  # noqa: E402

import robolab.constants  # noqa: E402

from imagined_future.video_geometry import center_crop_video, difference_alignment  # noqa: E402


def clone_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return value


def flatten_tree(value: dict[str, Any], prefix: str = "") -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for key, item in value.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, dict):
            output.update(flatten_tree(item, path))
        elif isinstance(item, torch.Tensor):
            output[path] = item.detach().cpu()
    return output


def state_digest(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for path, tensor in sorted(flatten_tree(state).items()):
        if not (path.startswith("articulation/") or path.startswith("rigid_object/")):
            continue
        value = tensor.contiguous()
        digest.update(path.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_vector(state: dict[str, Any], group: str) -> np.ndarray:
    selected: list[np.ndarray] = []
    for path, tensor in sorted(flatten_tree(state).items()):
        if not (path.endswith("joint_position") or path.endswith("root_pose")):
            continue
        if group == "robot" and not path.startswith("articulation/robot/"):
            continue
        if group == "object" and not path.startswith("rigid_object/"):
            continue
        if group in {"object_position", "object_orientation"}:
            if not (path.startswith("rigid_object/") and path.endswith("root_pose")):
                continue
            root_pose = tensor[0].double().reshape(-1).numpy()
            selected.append(root_pose[:3] if group == "object_position" else root_pose[3:7])
            continue
        if group == "all" and not (
            path.startswith("articulation/robot/") or path.startswith("rigid_object/")
        ):
            continue
        selected.append(tensor[0].double().reshape(-1).numpy())
    if not selected:
        raise ValueError(f"state group has no leaves: {group}")
    return np.concatenate(selected)


def target_object_position(state: dict[str, Any], object_name: str) -> np.ndarray:
    try:
        root_pose = state["rigid_object"][object_name]["root_pose"]
    except KeyError as error:
        raise ValueError(f"target object {object_name!r} is absent from scene state") from error
    return root_pose[0].detach().cpu().double().reshape(-1).numpy()[:3]


def projection(value: np.ndarray, recipient: np.ndarray, donor: np.ndarray) -> float:
    direction = donor.astype(np.float64) - recipient.astype(np.float64)
    denominator = float(np.square(direction).sum())
    if denominator == 0.0:
        return float("nan")
    return float(((value.astype(np.float64) - recipient.astype(np.float64)) * direction).sum() / denominator)


def response_metadata(response: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key, value in response.items():
        if key in {"action", "video"}:
            continue
        if isinstance(value, np.ndarray):
            metadata[key] = value.tolist()
        elif isinstance(value, np.generic):
            metadata[key] = value.item()
        else:
            metadata[key] = value
    return metadata


def run_future_selection(
    *,
    get_env,
    restore,
    pack,
    client,
    branch_state: dict[str, Any],
    initial_request: dict[str, Any],
    native_responses: dict[int, dict[str, Any]],
    recorded_actions: np.ndarray,
    study_id: str,
    progress,
    recorded_environment_seed: int,
) -> None:
    """Rank predicted futures against a goal image, insert, and roll to termination."""

    # Goal image: continue the recorded successful episode from the branch point
    # to one step before its success termination (Isaac Lab auto-resets on the
    # terminating step), in the same single environment.
    observation, _restored = restore(branch_state)
    env = get_env()
    for action_step in recorded_actions[args.branch_step : -1]:
        tensor = torch.from_numpy(action_step).unsqueeze(0).to(device=env.device, dtype=torch.float32)
        next_observation, _reward, term, trunc, _info = env.step(tensor)
        if bool(term[0].item() or trunc[0].item()):
            break
        observation = next_observation
    goal_image = np.asarray(pack(observation)["observation/image"], dtype=np.uint8)
    goal_path = args.output_dir / "goal_video.npz"
    np.savez_compressed(goal_path, video=np.repeat(goal_image[None], 33, axis=0))
    request = dict(initial_request)
    request.update(research_mode="register_foreign_executed", research_id=f"{study_id}-goal", research_donor_path=str(goal_path))
    client.client.infer(request)
    seeds = [int(seed) for seed in args.branch_seeds]
    request = dict(initial_request)
    request.update(
        research_mode="score_records",
        research_reference_id=f"{study_id}-goal",
        research_record_ids=[f"{study_id}-native-{seed}" for seed in seeds],
    )
    distances = {int(key.rsplit("-", 1)[1]): float(value) for key, value in client.client.infer(request)["research_distances"].items()}
    best = min(seeds, key=lambda seed: (distances[seed], seed))
    worst = max(seeds, key=lambda seed: (distances[seed], -seed))
    progress("futures_ranked", best=best, worst=worst, distances=distances)

    first_chunks: dict[str, np.ndarray] = {
        f"candidate_{seed}": np.asarray(native_responses[seed]["action"], dtype=np.float32) for seed in seeds
    }
    insertion_projection: dict[str, float] = {}
    for source_name, source in (("best", best), ("worst", worst)):
        for recipient in [seed for seed in seeds if seed != source][: args.selection_recipients]:
            label = f"{source_name}_into_{recipient}"
            request = dict(initial_request)
            request.update(
                research_mode="donor",
                research_id=f"{study_id}-insert-{label}",
                research_seed=recipient,
                research_recipient_id=f"{study_id}-native-{recipient}",
                research_donor_id=f"{study_id}-native-{source}",
            )
            action = np.asarray(client.client.infer(request)["action"], dtype=np.float32)
            first_chunks[f"inserted_{label}"] = action
            insertion_projection[label] = projection(
                action,
                np.asarray(native_responses[recipient]["action"], dtype=np.float32),
                np.asarray(native_responses[source]["action"], dtype=np.float32),
            )
    progress("insertions_computed", count=len(insertion_projection))

    outcomes: dict[str, list[dict[str, Any]]] = {}
    for label, first_raw in first_chunks.items():
        outcomes[label] = []
        for continuation in args.continuation_seeds:
            observation, _restored = restore(branch_state)
            env = get_env()
            chunk = client._postprocess_chunk(first_raw)
            steps, query, success, truncated, capped = 0, 0, False, False, False
            while True:
                ended = False
                for action_step in chunk:
                    tensor = torch.from_numpy(action_step).unsqueeze(0).to(device=env.device, dtype=torch.float32)
                    observation, _reward, term, trunc, _info = env.step(tensor)
                    steps += 1
                    if bool(term[0].item()) or bool(trunc[0].item()):
                        truncated = bool(trunc[0].item())
                        success = bool(term[0].item()) and not truncated
                        ended = True
                        break
                    if steps >= args.selection_max_steps:
                        capped = ended = True
                        break
                if ended:
                    break
                request = pack(observation)
                request.update(
                    research_mode="native",
                    research_seed=int(continuation),
                    research_id=f"{study_id}-roll-{label}-c{continuation}-q{query}",
                )
                query += 1
                chunk = client._postprocess_chunk(np.asarray(client.client.infer(request)["action"], dtype=np.float32))
            outcomes[label].append(
                {"continuation_seed": int(continuation), "success": success, "truncated": truncated, "capped": capped, "steps": steps}
            )
            progress("rollout_completed", label=label, continuation=int(continuation), success=success, steps=steps)

    def rate(labels: list[str]) -> float | None:
        values = [item["success"] for label in labels for item in outcomes.get(label, [])]
        return float(np.mean(values)) if values else None

    candidate_labels = [f"candidate_{seed}" for seed in seeds]
    summary = {
        "scope": "Cosmos 3 future selection by goal-image latent distance; closed-loop RoboLab success",
        "task": args.task,
        "study_id": study_id,
        "environment_seed": recorded_environment_seed,
        "branch_step": args.branch_step,
        "candidate_seeds": seeds,
        "continuation_seeds": args.continuation_seeds,
        "ranking": "L2 distance between predicted future latents and the encoded near-final frame of the recorded successful episode",
        "goal_distances": {str(seed): distances[seed] for seed in seeds},
        "best_seed": best,
        "worst_seed": worst,
        "insertion_projection_toward_source": insertion_projection,
        "success_rates": {
            "random_candidate": rate(candidate_labels),
            "best_candidate_direct": rate([f"candidate_{best}"]),
            "worst_candidate_direct": rate([f"candidate_{worst}"]),
            "best_inserted": rate([label for label in first_chunks if label.startswith("inserted_best_")]),
            "worst_inserted": rate([label for label in first_chunks if label.startswith("inserted_worst_")]),
        },
        "candidate_success_rates": {str(seed): rate([f"candidate_{seed}"]) for seed in seeds},
        "outcomes": outcomes,
    }
    np.savez_compressed(args.output_dir / "first_chunks.npz", **first_chunks)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["success_rates"], indent=2), flush=True)


def main() -> None:
    if len(set(args.branch_seeds)) != len(args.branch_seeds):
        raise ValueError("branch seeds must be unique")
    if (args.output_dir / "summary.json").exists():
        raise FileExistsError(f"refusing to overwrite completed run: {args.output_dir}")
    if args.branch_step < 0:
        raise ValueError("branch_step must be nonnegative")
    if args.factorize_selected_donor and not args.factorization_object_prim:
        raise ValueError("--factorization-object-prim is required for donor factorization")
    if args.native_screen_only and not args.target_object_name:
        raise ValueError("--target-object-name is required for a native population screen")
    frozen_values = (args.frozen_recipient_seed, args.frozen_donor_seed)
    if any(value is not None for value in frozen_values) != all(
        value is not None for value in frozen_values
    ):
        raise ValueError("frozen recipient and donor seeds must be provided together")
    if args.native_screen_only and any(value is not None for value in frozen_values):
        raise ValueError("native screening selects its own frozen pair")
    if args.mechanism_suite and (
        any(value is None for value in frozen_values) or args.natural_control_seed is None
    ):
        raise ValueError("the mechanism suite requires a frozen pair and a natural-control seed")
    if all(value is not None for value in frozen_values):
        frozen_pair = (int(args.frozen_recipient_seed), int(args.frozen_donor_seed))
        if frozen_pair[0] == frozen_pair[1] or not set(frozen_pair) <= set(args.branch_seeds):
            raise ValueError("frozen recipient/donor seeds must be distinct branch seeds")
    else:
        frozen_pair = None
    if args.natural_control_seed is not None:
        if frozen_pair is None:
            raise ValueError("a natural control requires a frozen recipient/donor pair")
        if args.natural_control_seed not in args.branch_seeds:
            raise ValueError("natural-control seed must be included in branch seeds")
        if args.natural_control_seed in frozen_pair:
            raise ValueError("natural-control seed must differ from the frozen pair")
    study_id = args.study_id or f"{args.task.lower()}-step{args.branch_step}-{args.output_dir.parent.name}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recorded_env_cfg_path = args.recorded_hdf5.parent / "env_cfg.json"
    if not recorded_env_cfg_path.exists():
        raise FileNotFoundError(
            f"recorded environment config is missing: {recorded_env_cfg_path}"
        )
    recorded_env_cfg = json.loads(recorded_env_cfg_path.read_text())
    recorded_environment_seed = int(recorded_env_cfg["seed"])

    def progress(phase: str, **details: Any) -> None:
        record = {"phase": phase, **details}
        with (args.output_dir / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"BRANCH_PROGRESS {json.dumps(record, sort_keys=True)}", flush=True)

    set_output_dir(str(args.output_dir / "robolab_output"))
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
    robolab.constants.RECORD_IMAGE_DATA = False
    robolab.constants.VERBOSE = False

    auto_register_droid_envs(task=args.task, cameras=WRIST_LEFT_RIGHT_HEAD)
    task_envs = get_envs(task=args.task)
    if task_envs != [args.task]:
        raise ValueError(f"expected one exact registered task, got {task_envs}")
    env, env_cfg = create_env(args.task, device=args.device, num_envs=1, use_fabric=True)
    progress("environment_created")
    client = Cosmos3Client(remote_host=args.remote_host, remote_port=args.remote_port)
    progress("server_connected")

    base_initial_state: dict[str, Any] | None = None
    prefix_actions = np.empty((0, 8), dtype=np.float32)
    expected_branch_digest: str | None = None

    def pack(observation: dict[str, Any]) -> dict[str, Any]:
        extracted = client._extract_observation(observation, env_id=0)
        return client._pack_request(extracted, env_cfg.instruction)

    def restore(branch_state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal env, env_cfg
        if args.restore_strategy == "fresh_replay":
            env.close()
            env, fresh_env_cfg = create_env(
                args.task,
                device=args.device,
                num_envs=1,
                use_fabric=True,
            )
            if fresh_env_cfg.instruction != env_cfg.instruction:
                raise RuntimeError("fresh environment changed the task instruction")
            env_cfg = fresh_env_cfg
            observation, _ = env.reset()
            restore_recorded_initial_state(env, str(args.recorded_hdf5), 0)
            validator = StateValidator(str(args.recorded_hdf5), 0, tolerance=0.0)
            for step, action_step in enumerate(prefix_actions):
                tensor = torch.from_numpy(action_step).unsqueeze(0).to(
                    device=env.device,
                    dtype=torch.float32,
                )
                observation, _reward, term, trunc, _info = env.step(tensor)
                validator.check_step(env, step)
                if bool(term[0].item() or trunc[0].item()):
                    raise RuntimeError("recorded prefix terminated before the requested branch point")
            if validator.max_drift != 0.0:
                raise RuntimeError(
                    f"fresh recorded-prefix replay drifted by {validator.max_drift} at "
                    f"{validator.max_drift_path} step {validator.max_drift_step}"
                )
            restored = env.scene.get_state(is_relative=True)
            if expected_branch_digest is not None and state_digest(restored) != expected_branch_digest:
                raise RuntimeError("fresh recorded-prefix replay changed the branch state")
            return observation, restored

        env.reset_eval_state()
        env.reset()
        ids = torch.tensor([0], device=env.device, dtype=torch.long)
        get_world(env).reset_predicate_state(ids)
        use_prefix_replay = args.restore_strategy == "replay" and len(prefix_actions) > 0
        replay_state = base_initial_state if use_prefix_replay else branch_state
        if replay_state is None:
            raise RuntimeError("base initial state is not initialized")
        env.reset_to(clone_tree(replay_state), env_ids=None, is_relative=True)
        observation = env.observation_manager.compute()
        for action_step in prefix_actions if use_prefix_replay else ():
            tensor = torch.from_numpy(action_step).unsqueeze(0).to(device=env.device, dtype=torch.float32)
            observation, _reward, term, trunc, _info = env.step(tensor)
            if bool(term[0].item() or trunc[0].item()):
                raise RuntimeError("recorded prefix terminated before the requested branch point")
        restored = env.scene.get_state(is_relative=True)
        if expected_branch_digest is not None and state_digest(restored) != expected_branch_digest:
            raise RuntimeError(f"{args.restore_strategy} did not recover the exact branch state")
        return observation, restored

    def execute(
        branch_state: dict[str, Any],
        fixed_request: dict[str, Any],
        response: dict[str, Any],
        label: str,
        *,
        require_full_video: bool = True,
    ) -> dict[str, Any]:
        _observation, restored = restore(branch_state)
        raw_action = np.asarray(response["action"], dtype=np.float32)
        action = client._postprocess_chunk(raw_action)
        frames = [np.asarray(fixed_request["observation/image"], dtype=np.uint8)]
        states = [clone_tree(restored)] if args.factorize_selected_donor else None
        terminated = False
        for action_step in action:
            tensor = torch.from_numpy(action_step).unsqueeze(0).to(device=env.device, dtype=torch.float32)
            observation, _reward, term, trunc, _info = env.step(tensor)
            frames.append(np.asarray(pack(observation)["observation/image"], dtype=np.uint8))
            if states is not None:
                states.append(clone_tree(env.scene.get_state(is_relative=True)))
            terminated = bool(term[0].item() or trunc[0].item())
            if terminated:
                break
        if require_full_video and len(frames) != 33:
            raise RuntimeError(f"{label} terminated after {len(frames) - 1} actions; full donor video required")
        endpoint = env.scene.get_state(is_relative=True)
        donor_path = args.output_dir / f"{label}.npz"
        np.savez_compressed(
            donor_path,
            video=np.stack(frames),
            action=raw_action,
            executed_action=action,
        )
        return {
            "label": label,
            "raw_action": raw_action,
            "executed_action": action,
            "video_path": donor_path,
            "restored_state": restored,
            "endpoint_state": clone_tree(endpoint),
            "states": states,
            "terminated": terminated,
            "executed_action_count": len(frames) - 1,
        }

    try:
        initial_observation, _ = env.reset()
        restore_recorded_initial_state(env, str(args.recorded_hdf5), 0)
        base_initial_state = clone_tree(env.scene.get_state(is_relative=True))
        progress("recorded_state_restored")
        recorded_actions = np.asarray(
            load_hdf5_episode_data(str(args.recorded_hdf5), 0, "actions"),
            dtype=np.float32,
        )
        if args.branch_step > len(recorded_actions):
            raise ValueError(
                f"branch_step {args.branch_step} exceeds recorded trajectory length {len(recorded_actions)}"
            )
        prefix_actions = recorded_actions[: args.branch_step].copy()
        prefix_validator = StateValidator(str(args.recorded_hdf5), 0, tolerance=0.0)
        for step, action_step in enumerate(prefix_actions):
            tensor = torch.from_numpy(action_step).unsqueeze(0).to(device=env.device, dtype=torch.float32)
            initial_observation, _reward, term, trunc, _info = env.step(tensor)
            prefix_validator.check_step(env, step)
            if bool(term[0].item() or trunc[0].item()):
                raise RuntimeError("recorded prefix terminated before the requested branch point")
        branch_state = clone_tree(env.scene.get_state(is_relative=True))
        expected_branch_digest = state_digest(branch_state)
        if prefix_validator.max_drift != 0.0:
            raise RuntimeError(
                f"recorded prefix replay drifted by {prefix_validator.max_drift} at "
                f"{prefix_validator.max_drift_path} step {prefix_validator.max_drift_step}"
            )
        progress("branch_point_reached", branch_step=args.branch_step, prefix_maximum_state_error=0.0)
        initial_observation = env.observation_manager.compute()
        initial_request = pack(initial_observation)
        if args.fixed_current_video is not None:
            with np.load(args.fixed_current_video, allow_pickle=False) as payload:
                fixed_video = np.asarray(payload["video"])
            if fixed_video.shape != (33, 540, 640, 3) or fixed_video.dtype != np.uint8:
                raise ValueError(
                    "fixed current video must contain uint8 video with shape (33, 540, 640, 3)"
                )
            initial_request["observation/image"] = fixed_video[0].copy()
        initial_image = np.asarray(initial_request["observation/image"], dtype=np.uint8)

        restore_digests = []
        restore_image_errors = []
        for _ in range(3):
            replay_observation, replay_state = restore(branch_state)
            restore_digests.append(state_digest(replay_state))
            replay_image = np.asarray(pack(replay_observation)["observation/image"], dtype=np.uint8)
            restore_image_errors.append(int(np.abs(replay_image.astype(np.int16) - initial_image).max()))
        if len(set(restore_digests)) != 1:
            raise RuntimeError(f"branch state restore is not exact: {restore_digests}")
        if args.prospective_capability:
            from imagined_future.cosmos3_capability import run_prospective_capability

            run_prospective_capability(
                args=args, get_env=lambda: env, restore=restore, pack=pack, client=client,
                branch_state=branch_state, initial_request=initial_request,
                instruction=env_cfg.instruction, study_id=study_id,
                environment_seed=recorded_environment_seed, progress=progress,
                restore_audit={"state_digests": restore_digests,
                               "image_maximum_absolute_errors": restore_image_errors,
                               "prefix_maximum_state_error": prefix_validator.max_drift},
            )
            progress("completed")
            os._exit(0)
        progress(
            "restore_audit_passed",
            restore_strategy=args.restore_strategy,
            state_digest=restore_digests[0],
            rerender_image_errors=restore_image_errors,
            model_current_observation="cached_original",
        )

        native_responses: dict[int, dict[str, Any]] = {}
        native_runs: dict[int, dict[str, Any]] = {}
        execute_native_seeds = (
            set(frozen_pair) if frozen_pair is not None else set(args.branch_seeds)
        )
        if args.mechanism_suite:
            execute_native_seeds.add(int(args.natural_control_seed))
        server_state_hashes = set()
        for seed in args.branch_seeds:
            request = dict(initial_request)
            request.update(
                research_mode="native",
                research_seed=seed,
                research_id=f"{study_id}-native-{seed}",
            )
            response = client.client.infer(request)
            native_responses[seed] = response
            server_state_hashes.add(response["research_state_hash"])
            if not args.native_screen_only and seed in execute_native_seeds:
                native_runs[seed] = execute(
                    branch_state, initial_request, response, f"native_{seed}"
                )
                progress("native_branch_completed", seed=seed)
            else:
                progress("native_response_completed", seed=seed)
        if len(server_state_hashes) != 1:
            raise RuntimeError(f"native server state hashes differ: {server_state_hashes}")

        native_action_pair_distances = {
            (left, right): float(
                np.linalg.norm(
                    np.asarray(native_responses[left]["action"], dtype=np.float32)
                    - np.asarray(native_responses[right]["action"], dtype=np.float32)
                )
            )
            for left, right in combinations(args.branch_seeds, 2)
        }
        if args.native_screen_only:
            recipient_seed, donor_seed = max(
                native_action_pair_distances,
                key=lambda pair: (native_action_pair_distances[pair], -pair[0], -pair[1]),
            )
            for seed in (recipient_seed, donor_seed):
                native_runs[seed] = execute(
                    branch_state,
                    initial_request,
                    native_responses[seed],
                    f"native_{seed}",
                )
                progress("selected_native_branch_completed", seed=seed)
        elif frozen_pair is not None:
            recipient_seed, donor_seed = frozen_pair

        repeat_seed = (
            recipient_seed
            if args.native_screen_only or frozen_pair is not None
            else args.branch_seeds[0]
        )
        repeat_run = execute(
            branch_state,
            initial_request,
            native_responses[repeat_seed],
            f"native_{repeat_seed}_repeat",
        )
        repeat_reference_digest = state_digest(native_runs[repeat_seed]["endpoint_state"])
        repeat_endpoint_digest = state_digest(repeat_run["endpoint_state"])
        if repeat_endpoint_digest != repeat_reference_digest:
            raise RuntimeError(
                "identical continuation from the restored branch state was not deterministic: "
                f"{repeat_endpoint_digest} != {repeat_reference_digest}"
            )
        progress("continuation_repeat_audit_passed", seed=repeat_seed)

        endpoint_vectors = {seed: state_vector(run["endpoint_state"], "all") for seed, run in native_runs.items()}
        pair_distances = {
            (left, right): float(np.linalg.norm(endpoint_vectors[left] - endpoint_vectors[right]))
            for left, right in combinations(native_runs, 2)
        }
        if not args.native_screen_only and frozen_pair is None:
            recipient_seed, donor_seed = max(pair_distances, key=pair_distances.get)
        progress("donor_pair_selected", recipient_seed=recipient_seed, donor_seed=donor_seed)

        if args.native_screen_only:
            groups = ("all", "robot", "object", "object_position", "object_orientation")
            recipient_action = native_runs[recipient_seed]["raw_action"]
            donor_action = native_runs[donor_seed]["raw_action"]
            recipient_endpoints = {
                group: state_vector(native_runs[recipient_seed]["endpoint_state"], group)
                for group in groups
            }
            donor_endpoints = {
                group: state_vector(native_runs[donor_seed]["endpoint_state"], group)
                for group in groups
            }
            summary = {
                "scope": (
                    "native-only population screen; no future transplant or attention "
                    "intervention was evaluated"
                ),
                "task": args.task,
                "study_id": study_id,
                "branch_step": args.branch_step,
                "restore_strategy": args.restore_strategy,
                "prefix_maximum_state_error": prefix_validator.max_drift,
                "instruction": env_cfg.instruction,
                "recorded_hdf5": str(args.recorded_hdf5),
                "recorded_env_cfg": str(recorded_env_cfg_path),
                "environment_seed": recorded_environment_seed,
                "branch_seeds": args.branch_seeds,
                "selection_rule": (
                    "maximum native action L2 among all frozen seeds; ties use the lower "
                    "ordered seed pair; only that pair is physically executed"
                ),
                "recipient_seed": recipient_seed,
                "donor_seed": donor_seed,
                "native_pairwise_action_l2": {
                    f"{left}:{right}": distance
                    for (left, right), distance in native_action_pair_distances.items()
                },
                "native_pairwise_endpoint_l2": {
                    f"{left}:{right}": distance
                    for (left, right), distance in pair_distances.items()
                },
                "native_action_l2": float(np.linalg.norm(donor_action - recipient_action)),
                "native_endpoint_l2": {
                    group: float(
                        np.linalg.norm(donor_endpoints[group] - recipient_endpoints[group])
                    )
                    for group in groups
                },
                "native_target_object_position_l2": float(
                    np.linalg.norm(
                        target_object_position(
                            native_runs[donor_seed]["endpoint_state"],
                            args.target_object_name,
                        )
                        - target_object_position(
                            native_runs[recipient_seed]["endpoint_state"],
                            args.target_object_name,
                        )
                    )
                ),
                "target_object_name": args.target_object_name,
                "restore_state_digests": restore_digests,
                "restore_image_maximum_absolute_errors": restore_image_errors,
                "continuation_repeat_audit": {
                    "seed": repeat_seed,
                    "reference_endpoint_state_digest": repeat_reference_digest,
                    "repeat_endpoint_state_digest": repeat_endpoint_digest,
                    "exact": True,
                },
                "server_state_hash": next(iter(server_state_hashes)),
                "native": {
                    str(seed): {
                        "selected_for_physical_execution": seed in native_runs,
                        "endpoint_state_digest": (
                            state_digest(native_runs[seed]["endpoint_state"])
                            if seed in native_runs
                            else None
                        ),
                        "video_path": (
                            str(native_runs[seed]["video_path"])
                            if seed in native_runs
                            else None
                        ),
                        "server": response_metadata(native_responses[seed]),
                    }
                    for seed in args.branch_seeds
                },
                "interventions_evaluated": False,
            }
            (args.output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n"
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            progress("completed")
            return

        for seed, run in native_runs.items():
            register_request = dict(initial_request)
            register_request.update(
                research_mode="register_executed",
                research_id=f"{study_id}-executed-{seed}",
                research_donor_path=str(run["video_path"]),
            )
            registered = client.client.infer(register_request)
            if registered["research_state_hash"] not in server_state_hashes:
                raise RuntimeError("executed donor registration changed the state fingerprint")
            progress("executed_donor_registered", seed=seed)
        if args.mechanism_suite and args.foreign_donor_video is not None:
            register_request = dict(initial_request)
            register_request.update(
                research_mode="register_foreign_executed",
                research_id=f"{study_id}-foreign",
                research_donor_path=str(args.foreign_donor_video),
            )
            registered = client.client.infer(register_request)
            if registered["research_state_hash"] not in server_state_hashes:
                raise RuntimeError("foreign donor registration changed the state fingerprint")
            progress("foreign_donor_registered", video=str(args.foreign_donor_video))

        if args.future_selection:
            run_future_selection(
                get_env=lambda: env,
                restore=restore,
                pack=pack,
                client=client,
                branch_state=branch_state,
                initial_request=initial_request,
                native_responses=native_responses,
                recorded_actions=recorded_actions,
                study_id=study_id,
                progress=progress,
                recorded_environment_seed=recorded_environment_seed,
            )
            progress("completed")
            # Isaac Sim shutdown can hang after many environment re-creations;
            # the summary is already on disk, so leave the process directly.
            os._exit(0)

        view_cell_labels: dict[str, str] = {}
        if args.view_factorization:
            if frozen_pair is None:
                raise ValueError("view factorization requires a frozen recipient/donor pair")
            recipient_video = np.load(native_runs[frozen_pair[0]]["video_path"], allow_pickle=False)["video"]
            donor_video = np.load(native_runs[frozen_pair[1]]["video_path"], allow_pickle=False)["video"]
            wrist_rows = slice(0, 360)  # RoboLab Cosmos 3 client: wrist tile on top
            exterior_rows = slice(360, 540)  # left and right exterior tiles below
            for cell, rows in (("view_wrist_from_donor", wrist_rows), ("view_exterior_from_donor", exterior_rows)):
                video = recipient_video.copy()
                video[1:, rows] = donor_video[1:, rows]
                path = args.output_dir / f"target_{cell}.npz"
                np.savez_compressed(path, video=video)
                register_request = dict(initial_request)
                register_request.update(
                    research_mode="register_executed",
                    research_id=f"{study_id}-{cell}",
                    research_donor_path=str(path),
                )
                registered = client.client.infer(register_request)
                if registered["research_state_hash"] not in server_state_hashes:
                    raise RuntimeError("view-factor registration changed the state fingerprint")
                view_cell_labels[cell] = f"{study_id}-{cell}"
            progress("view_factors_registered", cells=sorted(view_cell_labels))

        factorization_report = None
        state_cell_donor_ids: dict[str, str] = {}
        composite_cell_donor_ids: dict[str, str] = {}
        if args.factorize_selected_donor:
            recipient_states = native_runs[recipient_seed]["states"]
            donor_states = native_runs[donor_seed]["states"]
            if recipient_states is None or donor_states is None:
                raise RuntimeError("factorization requires saved native trajectory states")
            object_name = Path(args.factorization_object_prim).name
            if object_name not in recipient_states[0].get("rigid_object", {}):
                raise ValueError(
                    f"factorization object {object_name!r} is absent from the RoboLab scene state"
                )
            env.close()
            env, render_env_cfg = create_env(
                args.task,
                device=args.device,
                num_envs=1,
                use_fabric=False,
            )
            if render_env_cfg.instruction != env_cfg.instruction:
                raise RuntimeError("non-Fabric render environment changed the task instruction")
            state_cell_audits = {}
            state_cell_videos = {}
            for cell, use_robot, use_object in (
                ("o0r0", False, False),
                ("o0r1", True, False),
                ("o1r0", False, True),
                ("o1r1", True, True),
            ):
                frames = [initial_image.copy()]
                state_errors = []
                for recipient_state, donor_state in zip(
                    recipient_states[1:], donor_states[1:], strict=True
                ):
                    hybrid_state = clone_tree(recipient_state)
                    if use_robot:
                        hybrid_state["articulation"]["robot"] = clone_tree(
                            donor_state["articulation"]["robot"]
                        )
                    if use_object:
                        hybrid_state["rigid_object"][object_name] = clone_tree(
                            donor_state["rigid_object"][object_name]
                        )
                    observation, _ = env.reset_to(
                        hybrid_state, env_ids=None, is_relative=True
                    )
                    realized_state = env.scene.get_state(is_relative=True)
                    exact = state_digest(realized_state) == state_digest(hybrid_state)
                    state_errors.append(0.0 if exact else float("inf"))
                    if not exact:
                        raise RuntimeError(f"state-factorized cell {cell} did not restore exactly")
                    frames.append(np.asarray(pack(observation)["observation/image"], dtype=np.uint8))
                video = np.stack(frames)
                if video.shape != (33, 540, 640, 3):
                    raise RuntimeError(f"state-factorized cell {cell} has shape {video.shape}")
                state_cell_videos[cell] = video
                donor_path = args.output_dir / f"target_state_cell_{cell}.npz"
                np.savez_compressed(
                    donor_path,
                    video=video,
                    recipient_seed=np.asarray(recipient_seed),
                    donor_seed=np.asarray(donor_seed),
                    object_name=np.asarray(object_name),
                )
                state_cell_audits[cell] = {
                    "robot_from_donor": use_robot,
                    "object_from_donor": use_object,
                    "maximum_state_restore_error": max(state_errors),
                    "video_path": str(donor_path),
                }

            video_contrasts = {}
            for left, right in combinations(state_cell_videos, 2):
                difference = np.abs(
                    state_cell_videos[left].astype(np.int16)
                    - state_cell_videos[right].astype(np.int16)
                )
                video_contrasts[f"{left}:{right}"] = {
                    "maximum_absolute_rgb_difference": int(difference.max()),
                    "mean_absolute_rgb_difference": float(difference.mean()),
                }
            for left, right in (("o0r0", "o0r1"), ("o0r0", "o1r0")):
                if video_contrasts[f"{left}:{right}"]["maximum_absolute_rgb_difference"] == 0:
                    raise RuntimeError(f"state-factorized target videos {left} and {right} are identical")

            recipient_video = np.load(
                native_runs[recipient_seed]["video_path"], allow_pickle=False
            )["video"]
            donor_video = np.load(
                native_runs[donor_seed]["video_path"], allow_pickle=False
            )["video"]
            if recipient_video.shape != donor_video.shape or recipient_video.shape != (
                33,
                540,
                640,
                3,
            ):
                raise RuntimeError("native videos have incompatible factorization shapes")
            kernel_size = 2 * args.factorization_mask_dilation + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

            def difference_mask(left: np.ndarray, right: np.ndarray) -> np.ndarray:
                raw = np.max(
                    np.abs(left.astype(np.int16) - right.astype(np.int16)), axis=-1
                ) >= args.factorization_mask_threshold
                return np.stack(
                    [cv2.dilate(frame.astype(np.uint8), kernel).astype(bool) for frame in raw]
                )

            raw_robot_mask = difference_mask(
                state_cell_videos["o0r0"], state_cell_videos["o0r1"]
            )
            raw_object_mask = difference_mask(
                state_cell_videos["o0r0"], state_cell_videos["o1r0"]
            )
            raw_robot_mask[0] = False
            raw_object_mask[0] = False
            overlap_mask = raw_robot_mask & raw_object_mask
            object_mask = raw_object_mask
            robot_mask = raw_robot_mask & ~raw_object_mask
            if not robot_mask[1:].any() or not object_mask[1:].any():
                raise RuntimeError(
                    "object-priority mask partition left an empty robot or object factor"
                )
            composite_cell_videos = {}
            composite_cell_audits = {}
            for cell, use_robot, use_object in (
                ("o0r0", False, False),
                ("o0r1", True, False),
                ("o1r0", False, True),
                ("o1r1", True, True),
            ):
                mask = np.zeros(robot_mask.shape, dtype=bool)
                if use_robot:
                    mask |= robot_mask
                if use_object:
                    mask |= object_mask
                video = recipient_video.copy()
                video[mask] = donor_video[mask]
                if not np.array_equal(video[0], recipient_video[0]):
                    raise RuntimeError("masked factorization changed the current frame")
                donor_path = args.output_dir / f"target_composite_cell_{cell}.npz"
                np.savez_compressed(
                    donor_path,
                    video=video,
                    recipient_seed=np.asarray(recipient_seed),
                    donor_seed=np.asarray(donor_seed),
                    object_name=np.asarray(object_name),
                )
                composite_cell_videos[cell] = video
                composite_cell_audits[cell] = {
                    "robot_from_donor": use_robot,
                    "object_from_donor": use_object,
                    "replaced_pixel_fraction": float(mask[1:].mean()),
                    "video_path": str(donor_path),
                }

            target_designs = {
                "state": (state_cell_videos, state_cell_audits, state_cell_donor_ids),
                "composite": (
                    composite_cell_videos,
                    composite_cell_audits,
                    composite_cell_donor_ids,
                ),
            }
            decoded_target_audits = {}
            decoded_factor_edge_audits = {}
            for design, (videos, audits, donor_ids) in target_designs.items():
                roundtrip_videos = {}
                for cell, audit in audits.items():
                    record_id = f"{study_id}-{design}-cell-{cell}"
                    register_request = dict(initial_request)
                    register_request.update(
                        research_mode="register_executed",
                        research_id=record_id,
                        research_donor_path=audit["video_path"],
                        research_return_video=True,
                    )
                    registered = client.client.infer(register_request)
                    if registered["research_state_hash"] not in server_state_hashes:
                        raise RuntimeError(
                            f"{design}-factorized donor registration changed the state fingerprint"
                        )
                    donor_ids[cell] = record_id
                    roundtrip_videos[cell] = np.asarray(registered["video"], dtype=np.uint8)
                    np.savez_compressed(
                        args.output_dir / f"decoded_{design}_cell_{cell}.npz",
                        video=roundtrip_videos[cell],
                    )
                    progress("factorized_donor_registered", design=design, cell=cell)
                decoded_shapes = {decoded.shape for decoded in roundtrip_videos.values()}
                if len(decoded_shapes) != 1:
                    raise RuntimeError(
                        f"decoded {design} cells have inconsistent shapes: {decoded_shapes}"
                    )
                decoded_shape = next(iter(decoded_shapes))
                if len(decoded_shape) != 4 or decoded_shape[0] != 33:
                    raise RuntimeError(
                        f"decoded {design} targets have invalid shape {decoded_shape}"
                    )
                normalized_targets = {
                    candidate: center_crop_video(
                        candidate_video,
                        height=decoded_shape[1],
                        width=decoded_shape[2],
                    )
                    for candidate, candidate_video in videos.items()
                }
                design_audits = {}
                for cell, decoded in roundtrip_videos.items():
                    distances = {
                        candidate: float(
                            np.square(
                                decoded[1:].astype(np.float32)
                                - candidate_video[1:].astype(np.float32)
                            ).mean()
                        )
                        for candidate, candidate_video in normalized_targets.items()
                    }
                    nearest = min(
                        distances, key=lambda candidate: (distances[candidate], candidate)
                    )
                    design_audits[cell] = {
                        "nearest_raw_target_cell": nearest,
                        "correct_target_top1": nearest == cell,
                        "raw_target_shape": list(videos[cell].shape),
                        "decoded_target_shape": list(decoded.shape),
                        "raw_target_geometry_normalization": "center_crop_to_decoded_shape",
                        "raw_target_mean_squared_rgb_distances": distances,
                    }
                decoded_target_audits[design] = design_audits
                edge_audits = {}
                for factor, low, high in (
                    ("robot", "o0r0", "o0r1"),
                    ("robot", "o1r0", "o1r1"),
                    ("object", "o0r0", "o1r0"),
                    ("object", "o0r1", "o1r1"),
                ):
                    edge_audits[f"{low}:{high}"] = {
                        "factor": factor,
                        **difference_alignment(
                            normalized_targets[low][1:],
                            normalized_targets[high][1:],
                            roundtrip_videos[low][1:],
                            roundtrip_videos[high][1:],
                        ),
                    }
                decoded_factor_edge_audits[design] = edge_audits
                progress(
                    "factorized_decode_audit_completed",
                    design=design,
                    edge_direction_rate=float(
                        np.mean([audit["direction_preserved"] for audit in edge_audits.values()])
                    ),
                )

            factorization_report = {
                "recipient_seed": recipient_seed,
                "donor_seed": donor_seed,
                "object_name": object_name,
                "state_cells": state_cell_audits,
                "composite_cells": composite_cell_audits,
                "target_video_contrasts": video_contrasts,
                "decoded_target_audits": decoded_target_audits,
                "decoded_factor_edge_audits": decoded_factor_edge_audits,
                "decoded_factor_edge_direction_rate": {
                    design: float(
                        np.mean([audit["direction_preserved"] for audit in audits.values()])
                    )
                    for design, audits in decoded_factor_edge_audits.items()
                },
                "decoded_target_top1_rate": {
                    design: float(
                        np.mean([audit["correct_target_top1"] for audit in audits.values()])
                    )
                    for design, audits in decoded_target_audits.items()
                },
                "mask_threshold_rgb": args.factorization_mask_threshold,
                "mask_dilation_pixels": args.factorization_mask_dilation,
                "robot_mask_future_pixel_fraction": float(robot_mask[1:].mean()),
                "object_mask_future_pixel_fraction": float(object_mask[1:].mean()),
                "raw_robot_mask_future_pixel_fraction": float(
                    raw_robot_mask[1:].mean()
                ),
                "raw_object_mask_future_pixel_fraction": float(
                    raw_object_mask[1:].mean()
                ),
                "mask_overlap_future_pixel_fraction": float(overlap_mask[1:].mean()),
                "mask_overlap_policy": "object_priority_disjoint_partition",
                "state_composition": (
                    "recipient simulator state with robot and target-object subtrees replaced "
                    "factorially from the donor at every future frame; current frame held exactly fixed"
                ),
            }

        intervention_specs = {
            "self": {
                "research_mode": "native",
            },
            "predicted_donor": {
                "research_mode": "donor",
                "research_donor_id": f"{study_id}-native-{donor_seed}",
            },
            "executed_donor": {
                "research_mode": "donor",
                "research_donor_id": f"{study_id}-executed-{donor_seed}",
            },
            "gaussian_executed": {
                "research_mode": "gaussian",
                "research_donor_id": f"{study_id}-executed-{donor_seed}",
                "research_gaussian_seed": args.gaussian_seed,
            },
            "executed_self": {
                "research_mode": "donor",
                "research_donor_id": f"{study_id}-executed-{recipient_seed}",
            },
        }
        intervention_target_seeds: dict[str, int | None] = {
            "self": None,
            "predicted_donor": donor_seed,
            "executed_donor": donor_seed,
            "gaussian_executed": None,
            "executed_self": None,
        }
        if args.natural_control_seed is not None:
            intervention_specs["natural_control"] = {
                "research_mode": "donor",
                "research_donor_id": f"{study_id}-native-{args.natural_control_seed}",
            }
            intervention_target_seeds["natural_control"] = None
        if args.factorize_selected_donor:
            intervention_specs.update(
                {
                    **{
                        f"state_cell_{cell}": {
                            "research_mode": "donor",
                            "research_donor_id": record_id,
                        }
                        for cell, record_id in state_cell_donor_ids.items()
                    },
                    **{
                        f"composite_cell_{cell}": {
                            "research_mode": "donor",
                            "research_donor_id": record_id,
                        }
                        for cell, record_id in composite_cell_donor_ids.items()
                    },
                }
            )
            intervention_target_seeds.update(
                {
                    "state_cell_o0r0": None,
                    "state_cell_o0r1": donor_seed,
                    "state_cell_o1r0": donor_seed,
                    "state_cell_o1r1": donor_seed,
                    "composite_cell_o0r0": None,
                    "composite_cell_o0r1": donor_seed,
                    "composite_cell_o1r0": donor_seed,
                    "composite_cell_o1r1": donor_seed,
                }
            )
        if args.multi_donor:
            for candidate_seed in args.branch_seeds:
                if candidate_seed in {recipient_seed, donor_seed}:
                    continue
                for source, donor_id in (
                    ("predicted", f"{study_id}-native-{candidate_seed}"),
                    ("executed", f"{study_id}-executed-{candidate_seed}"),
                ):
                    label = f"{source}_donor_seed_{candidate_seed}"
                    intervention_specs[label] = {
                        "research_mode": "donor",
                        "research_donor_id": donor_id,
                    }
                    intervention_target_seeds[label] = candidate_seed
        if args.timing_sweep:
            intervention_specs.update(
                {
                    f"predicted_donor_step_{step}": {
                        "research_mode": "donor",
                        "research_donor_id": f"{study_id}-native-{donor_seed}",
                        "research_timing_steps": [step],
                    }
                    for step in range(4)
                }
            )
            intervention_target_seeds.update(
                {f"predicted_donor_step_{step}": donor_seed for step in range(4)}
            )
        if args.attention_mediation_layers is not None:
            if len(set(args.attention_mediation_layers)) != len(args.attention_mediation_layers):
                raise ValueError("attention mediation layers must be unique")
            for source, donor_id in (
                ("predicted", f"{study_id}-native-{donor_seed}"),
                ("executed", f"{study_id}-executed-{donor_seed}"),
            ):
                for scope in ("action", "nonfuture"):
                    label = f"{source}_donor_attention_{scope}"
                    intervention_specs[label] = {
                        "research_mode": "donor",
                        "research_donor_id": donor_id,
                        "research_attention_exclude_layers": args.attention_mediation_layers,
                        "research_attention_exclude_scope": scope,
                    }
                    intervention_target_seeds[label] = donor_seed
        if args.attention_kv_patch_layers is not None:
            selected_layers = args.attention_kv_patch_layers
            if len(set(selected_layers)) != len(selected_layers):
                raise ValueError("attention K/V patch layers must be unique")
            if any(layer < 0 or layer >= 36 for layer in selected_layers):
                raise ValueError("attention K/V patch layers must be in [0,36)")
            all_layers = list(range(36))
            cache_id = f"{study_id}-self-future-kv"
            intervention_specs.update(
                {
                    "self_kv_record": {
                        "research_mode": "self",
                        "research_donor_id": f"{study_id}-native-{recipient_seed}",
                        "research_attention_mode": "record",
                        "research_attention_cache_id": cache_id,
                        "research_attention_exclude_layers": all_layers,
                    },
                    "self_kv_patch_all": {
                        "research_mode": "self",
                        "research_donor_id": f"{study_id}-native-{recipient_seed}",
                        "research_attention_mode": "patch",
                        "research_attention_cache_id": cache_id,
                        "research_attention_exclude_layers": all_layers,
                    },
                }
            )
            intervention_target_seeds.update(
                {"self_kv_record": None, "self_kv_patch_all": None}
            )
            for source, donor_id in (
                ("predicted", f"{study_id}-native-{donor_seed}"),
                ("executed", f"{study_id}-executed-{donor_seed}"),
            ):
                conditions = {
                    f"{source}_donor_kv_patch_selected": selected_layers,
                    f"{source}_donor_kv_patch_all_action": all_layers,
                    f"{source}_donor_kv_patch_all_nonfuture": all_layers,
                }
                for label, layers in conditions.items():
                    intervention_specs[label] = {
                        "research_mode": "donor",
                        "research_donor_id": donor_id,
                        "research_attention_mode": "patch",
                        "research_attention_cache_id": cache_id,
                        "research_attention_exclude_layers": layers,
                        "research_attention_exclude_scope": (
                            "nonfuture" if label.endswith("nonfuture") else "action"
                        ),
                    }
                    intervention_target_seeds[label] = donor_seed
        for cell, record_id in view_cell_labels.items():
            intervention_specs[cell] = {"research_mode": "donor", "research_donor_id": record_id}
            intervention_target_seeds[cell] = donor_seed
        intervention_recipient_seeds: dict[str, int] = {}
        executed_labels: set[str] | None = None
        if args.mechanism_suite:
            native_id = lambda seed: f"{study_id}-native-{seed}"  # noqa: E731
            mechanism_specs: dict[str, dict[str, Any]] = {}
            mechanism_targets: dict[str, int | None] = {}
            # E2: every ordered predicted-future pair among the registered seeds.
            for left in args.branch_seeds:
                for right in args.branch_seeds:
                    if left == right:
                        continue
                    label = f"pair_{left}_from_{right}"
                    mechanism_specs[label] = {
                        "research_mode": "donor",
                        "research_seed": left,
                        "research_recipient_id": native_id(left),
                        "research_donor_id": native_id(right),
                    }
                    mechanism_targets[label] = right
                    intervention_recipient_seeds[label] = left
            # E1: single-call clamps, single-call native-state insertion, interpolation.
            for step in range(4):
                mechanism_specs[f"predicted_donor_clamp_step_{step}"] = {
                    "research_mode": "donor",
                    "research_donor_id": native_id(donor_seed),
                    "research_timing_steps": [step],
                }
                mechanism_specs[f"state_insert_step_{step}"] = {
                    "research_mode": "state_insert",
                    "research_donor_id": native_id(donor_seed),
                    "research_timing_steps": [step],
                }
                mechanism_targets[f"predicted_donor_clamp_step_{step}"] = donor_seed
                mechanism_targets[f"state_insert_step_{step}"] = donor_seed
            for alpha in (25, 50, 75):
                mechanism_specs[f"interpolate_alpha_{alpha}"] = {
                    "research_mode": "interpolate",
                    "research_donor_id": native_id(donor_seed),
                    "research_alpha": alpha / 100.0,
                }
                mechanism_targets[f"interpolate_alpha_{alpha}"] = donor_seed
            # E4: incoherent and foreign futures, and an executed natural control.
            for mode in ("scrambled", "reversed"):
                mechanism_specs[f"predicted_donor_{mode}"] = {
                    "research_mode": mode,
                    "research_donor_id": native_id(donor_seed),
                    "research_permutation_seed": args.gaussian_seed,
                }
                mechanism_targets[f"predicted_donor_{mode}"] = donor_seed
            mechanism_specs["executed_natural"] = {
                "research_mode": "donor",
                "research_donor_id": f"{study_id}-executed-{args.natural_control_seed}",
            }
            mechanism_targets["executed_natural"] = args.natural_control_seed
            if args.foreign_donor_video is not None:
                mechanism_specs["foreign_executed"] = {
                    "research_mode": "donor",
                    "research_donor_id": f"{study_id}-foreign",
                }
                mechanism_targets["foreign_executed"] = None
            # E3: layer groups, key/value components, then a natural-run cache.
            if args.attention_kv_patch_layers is not None:
                self_cache = f"{study_id}-self-future-kv"
                kv_conditions = {
                    "predicted_donor_kv_layers_00_11": (list(range(0, 12)), "kv"),
                    "predicted_donor_kv_layers_12_23": (list(range(12, 24)), "kv"),
                    "predicted_donor_kv_layers_24_35": (list(range(24, 36)), "kv"),
                    "predicted_donor_kv_all_but_16": ([layer for layer in range(36) if layer != 16], "kv"),
                    "predicted_donor_k_patch_all": (list(range(36)), "k"),
                    "predicted_donor_v_patch_all": (list(range(36)), "v"),
                }
                for label, (layers, components) in kv_conditions.items():
                    mechanism_specs[label] = {
                        "research_mode": "donor",
                        "research_donor_id": native_id(donor_seed),
                        "research_attention_mode": "patch",
                        "research_attention_cache_id": self_cache,
                        "research_attention_exclude_layers": layers,
                        "research_attention_exclude_scope": "action",
                        "research_attention_components": components,
                    }
                    mechanism_targets[label] = donor_seed
                natural_cache = f"{study_id}-natural-future-kv"
                mechanism_specs["natural_kv_record"] = {
                    "research_mode": "donor",
                    "research_donor_id": native_id(args.natural_control_seed),
                    "research_attention_mode": "record",
                    "research_attention_cache_id": natural_cache,
                    "research_attention_exclude_layers": list(range(36)),
                }
                mechanism_targets["natural_kv_record"] = args.natural_control_seed
                mechanism_specs["predicted_donor_natural_kv_patch_all"] = {
                    "research_mode": "donor",
                    "research_donor_id": native_id(donor_seed),
                    "research_attention_mode": "patch",
                    "research_attention_cache_id": natural_cache,
                    "research_attention_exclude_layers": list(range(36)),
                    "research_attention_exclude_scope": "action",
                }
                mechanism_targets["predicted_donor_natural_kv_patch_all"] = args.natural_control_seed
            intervention_specs.update(mechanism_specs)
            intervention_target_seeds.update(mechanism_targets)
            executed_labels = {
                "self",
                "predicted_donor",
                "executed_donor",
                "gaussian_executed",
                "executed_self",
                "natural_control",
                "executed_natural",
                "foreign_executed",
                "predicted_donor_scrambled",
                "predicted_donor_reversed",
                "state_insert_step_0",
                "interpolate_alpha_50",
                "predicted_donor_natural_kv_patch_all",
            }
        intervention_responses = {}
        intervention_runs = {}
        kv_patch_identity_action_errors: dict[str, float] = {}
        self_identity_action_maximum_error: float | None = None
        self_clamp_action_maximum_error: float | None = None
        for label, spec in intervention_specs.items():
            request = dict(initial_request)
            request.update(
                research_id=f"{study_id}-intervention-{label}",
                research_seed=recipient_seed,
                research_recipient_id=f"{study_id}-native-{recipient_seed}",
            )
            request.update(spec)
            response = client.client.infer(request)
            if label == "self":
                self_identity_action_maximum_error = float(
                    np.abs(
                        np.asarray(response["action"], dtype=np.float32)
                        - np.asarray(native_responses[recipient_seed]["action"], dtype=np.float32)
                    ).max()
                )
                if self_identity_action_maximum_error != 0.0:
                    raise RuntimeError(
                        "self-target recomputation changed native action by "
                        f"{self_identity_action_maximum_error}"
                    )
            if label == "gaussian_executed":
                for metric in (
                    "research_gaussian_norm_relative_error",
                    "research_gaussian_distance_relative_error",
                ):
                    if float(response[metric]) > 1e-5:
                        raise RuntimeError(f"Gaussian matching failed: {metric}={response[metric]}")
            if label == "self_kv_record":
                reference_action = np.asarray(intervention_responses["self"]["action"], dtype=np.float32)
                self_clamp_action_maximum_error = float(
                    np.abs(np.asarray(response["action"], dtype=np.float32) - reference_action).max()
                )
            if label == "self_kv_patch_all":
                reference_action = np.asarray(
                    intervention_responses["self_kv_record"]["action"], dtype=np.float32
                )
                action_error = float(
                    np.abs(np.asarray(response["action"], dtype=np.float32) - reference_action).max()
                )
                kv_patch_identity_action_errors[label] = action_error
                if action_error != 0.0:
                    raise RuntimeError(f"{label} changed self action by {action_error}")
            intervention_responses[label] = response
            if executed_labels is None or label in executed_labels:
                intervention_runs[label] = execute(
                    branch_state,
                    initial_request,
                    response,
                    label,
                    require_full_video=False,
                )
            else:
                intervention_runs[label] = {
                    "raw_action": np.asarray(response["action"], dtype=np.float32),
                    "endpoint_state": None,
                    "video_path": None,
                    "terminated": False,
                    "executed_action_count": 0,
                }
            progress("intervention_completed", label=label)

        recipient_run = native_runs[recipient_seed]
        donor_run = native_runs[donor_seed]
        recipient_action = recipient_run["raw_action"]
        donor_action = donor_run["raw_action"]
        groups = ("all", "robot", "object", "object_position", "object_orientation")
        recipient_endpoints = {group: state_vector(recipient_run["endpoint_state"], group) for group in groups}
        donor_endpoints = {group: state_vector(donor_run["endpoint_state"], group) for group in groups}
        interventions = {}
        for label, run in intervention_runs.items():
            response = intervention_responses[label]
            target_seed = intervention_target_seeds[label]
            target_action = (
                np.asarray(native_responses[target_seed]["action"], dtype=np.float32)
                if target_seed is not None
                else None
            )
            target_endpoints = (
                {
                    group: state_vector(native_runs[target_seed]["endpoint_state"], group)
                    for group in groups
                }
                if target_seed is not None and target_seed in native_runs
                else None
            )
            nearest_action_seed = min(
                native_responses,
                key=lambda seed: float(
                    np.linalg.norm(
                        run["raw_action"]
                        - np.asarray(native_responses[seed]["action"], dtype=np.float32)
                    )
                ),
            )
            executed = run["endpoint_state"] is not None
            own_recipient = intervention_recipient_seeds.get(label, recipient_seed)
            own_recipient_action = np.asarray(native_responses[own_recipient]["action"], dtype=np.float32)
            per_seed = {
                str(seed): {
                    "action_projection": projection(
                        run["raw_action"],
                        own_recipient_action,
                        np.asarray(native_responses[seed]["action"], dtype=np.float32),
                    ),
                    "action_l2": float(
                        np.linalg.norm(
                            run["raw_action"] - np.asarray(native_responses[seed]["action"], dtype=np.float32)
                        )
                    ),
                }
                for seed in native_responses
                if seed != own_recipient
            }
            if not executed:
                interventions[label] = {
                    "target_donor_seed": target_seed,
                    "recipient_seed": own_recipient,
                    "executed": False,
                    "action_donor_projection": projection(run["raw_action"], recipient_action, donor_action),
                    "action_target_donor_projection": (
                        projection(
                            run["raw_action"],
                            own_recipient_action,
                            np.asarray(native_responses[target_seed]["action"], dtype=np.float32),
                        )
                        if target_seed is not None
                        else None
                    ),
                    "action_l2_from_recipient": float(np.linalg.norm(run["raw_action"] - own_recipient_action)),
                    "action_by_native_seed": per_seed,
                    "nearest_native_action_seed": nearest_action_seed,
                    "correct_action_donor_top1": (
                        nearest_action_seed == target_seed if target_seed is not None else None
                    ),
                    "server": response_metadata(response),
                }
                continue
            nearest_endpoint_seed = {
                group: min(
                    native_runs,
                    key=lambda seed: float(
                        np.linalg.norm(
                            state_vector(run["endpoint_state"], group)
                            - state_vector(native_runs[seed]["endpoint_state"], group)
                        )
                    ),
                )
                for group in groups
            }
            interventions[label] = {
                "recipient_seed": own_recipient,
                "executed": True,
                "action_by_native_seed": per_seed,
                "target_donor_seed": target_seed,
                "action_donor_projection": projection(run["raw_action"], recipient_action, donor_action),
                "action_target_donor_projection": (
                    projection(run["raw_action"], recipient_action, target_action)
                    if target_action is not None
                    else None
                ),
                "action_l2_from_recipient": float(np.linalg.norm(run["raw_action"] - recipient_action)),
                "nearest_native_action_seed": nearest_action_seed,
                "correct_action_donor_top1": (
                    nearest_action_seed == target_seed if target_seed is not None else None
                ),
                "endpoint_donor_projection": {
                    group: projection(
                        state_vector(run["endpoint_state"], group),
                        recipient_endpoints[group],
                        donor_endpoints[group],
                    )
                    for group in groups
                },
                "endpoint_target_donor_projection": (
                    {
                        group: projection(
                            state_vector(run["endpoint_state"], group),
                            recipient_endpoints[group],
                            target_endpoints[group],
                        )
                        for group in groups
                    }
                    if target_endpoints is not None
                    else None
                ),
                "nearest_native_endpoint_seed": nearest_endpoint_seed,
                "correct_endpoint_donor_top1": (
                    {
                        group: nearest_endpoint_seed[group] == target_seed for group in groups
                    }
                    if target_seed is not None and target_seed in native_runs
                    else None
                ),
                "endpoint_l2_from_recipient": {
                    group: float(
                        np.linalg.norm(
                            state_vector(run["endpoint_state"], group) - recipient_endpoints[group]
                        )
                    )
                    for group in groups
                },
                "server": response_metadata(response),
                "video_path": str(run["video_path"]),
                "terminated": bool(run["terminated"]),
                "executed_action_count": int(run["executed_action_count"]),
            }

        factorial_effects = None
        if args.factorize_selected_donor:
            designs = {
                "state": {
                    "o0r0": "state_cell_o0r0",
                    "o0r1": "state_cell_o0r1",
                    "o1r0": "state_cell_o1r0",
                    "o1r1": "state_cell_o1r1",
                },
                "composite": {
                    "o0r0": "composite_cell_o0r0",
                    "o0r1": "composite_cell_o0r1",
                    "o1r0": "composite_cell_o1r0",
                    "o1r1": "composite_cell_o1r1",
                },
            }

            def contrast(cells: dict[str, float]) -> dict[str, float]:
                return {
                    "object_main_effect": 0.5
                    * (cells["o1r0"] + cells["o1r1"] - cells["o0r0"] - cells["o0r1"]),
                    "robot_main_effect": 0.5
                    * (cells["o0r1"] + cells["o1r1"] - cells["o0r0"] - cells["o1r0"]),
                    "interaction": cells["o1r1"] - cells["o1r0"] - cells["o0r1"] + cells["o0r0"],
                }

            factorial_effects = {}
            for design, labels in designs.items():
                action_cells = {
                    cell: interventions[label]["action_donor_projection"]
                    for cell, label in labels.items()
                }
                endpoint_cells = {
                    group: {
                        cell: interventions[label]["endpoint_donor_projection"][group]
                        for cell, label in labels.items()
                    }
                    for group in groups
                }
                factorial_effects[design] = {
                    "action_donor_projection_cells": action_cells,
                    "action_donor_projection_effects": contrast(action_cells),
                    "endpoint_donor_projection_cells": endpoint_cells,
                    "endpoint_donor_projection_effects": {
                        group: contrast(cells) for group, cells in endpoint_cells.items()
                    },
                }

        summary = {
            "scope": (
                "frozen same-state RoboLab population intervention"
                if frozen_pair is not None
                else "same-state RoboLab engineering pilot"
            ),
            "task": args.task,
            "study_id": study_id,
            "branch_step": args.branch_step,
            "restore_strategy": args.restore_strategy,
            "fixed_current_video": str(args.fixed_current_video) if args.fixed_current_video else None,
            "timing_sweep": args.timing_sweep,
            "attention_mediation_layers": args.attention_mediation_layers,
            "attention_kv_patch_layers": args.attention_kv_patch_layers,
            "kv_patch_identity_action_maximum_errors": kv_patch_identity_action_errors,
            "self_identity_action_maximum_error": self_identity_action_maximum_error,
            "self_clamp_action_maximum_error": self_clamp_action_maximum_error,
            "multi_donor": args.multi_donor,
            "mechanism_suite": args.mechanism_suite,
            "view_factorization": args.view_factorization,
            "foreign_donor_video": str(args.foreign_donor_video) if args.foreign_donor_video else None,
            "factorize_selected_donor": args.factorize_selected_donor,
            "factorization": factorization_report,
            "factorial_effects": factorial_effects,
            "prefix_maximum_state_error": prefix_validator.max_drift,
            "instruction": env_cfg.instruction,
            "recorded_hdf5": str(args.recorded_hdf5),
            "recorded_env_cfg": str(recorded_env_cfg_path),
            "environment_seed": recorded_environment_seed,
            "branch_seeds": args.branch_seeds,
            "frozen_pair_supplied": frozen_pair is not None,
            "natural_control_seed": args.natural_control_seed,
            "recipient_seed": recipient_seed,
            "donor_seed": donor_seed,
            "donor_selection": (
                "externally frozen maximum native action-L2 pair from the complete 16-seed screen"
                if frozen_pair is not None
                else "maximum physically executed native endpoint separation"
            ),
            "native_pairwise_endpoint_l2": {
                f"{left}:{right}": distance for (left, right), distance in pair_distances.items()
            },
            "native_action_l2": float(np.linalg.norm(donor_action - recipient_action)),
            "native_endpoint_l2": {
                group: float(np.linalg.norm(donor_endpoints[group] - recipient_endpoints[group]))
                for group in groups
            },
            "native_target_object_position_l2": (
                float(
                    np.linalg.norm(
                        target_object_position(
                            donor_run["endpoint_state"], args.target_object_name
                        )
                        - target_object_position(
                            recipient_run["endpoint_state"], args.target_object_name
                        )
                    )
                )
                if args.target_object_name
                else None
            ),
            "target_object_name": args.target_object_name,
            "restore_state_digests": restore_digests,
            "restore_image_maximum_absolute_errors": restore_image_errors,
            "continuation_repeat_audit": {
                "seed": repeat_seed,
                "reference_endpoint_state_digest": repeat_reference_digest,
                "repeat_endpoint_state_digest": repeat_endpoint_digest,
                "exact": True,
            },
            "server_state_hash": next(iter(server_state_hashes)),
            "native": {
                str(seed): {
                    "endpoint_state_digest": state_digest(run["endpoint_state"]),
                    "video_path": str(run["video_path"]),
                    "terminated": bool(run["terminated"]),
                    "executed_action_count": int(run["executed_action_count"]),
                    "server": response_metadata(native_responses[seed]),
                }
                for seed, run in native_runs.items()
            },
            "interventions": interventions,
        }
        np.savez_compressed(
            args.output_dir / "actions.npz",
            **{f"native_{seed}": np.asarray(response["action"], dtype=np.float32) for seed, response in native_responses.items()},
            **{f"intervention_{label}": run["raw_action"] for label, run in intervention_runs.items()},
        )
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary, indent=2, sort_keys=True))
        progress("completed")
    finally:
        env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if args.prospective_capability:
            from imagined_future.capability import freeze_json
            failure_path = args.output_dir / "setup_failure.json"
            if not failure_path.exists():
                freeze_json(failure_path, {"status": "error", "phase": "prospective capability setup",
                                          "error_type": type(error).__name__, "error": str(error)})
        print(f"RoboLab branch pilot failed: {error}", flush=True)
        traceback.print_exc()
        raise
