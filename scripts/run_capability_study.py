#!/usr/bin/env python3
"""Run prospective future selection and mechanistic search through task completion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from imagined_future.capability import ARMS, arm_manifest, derived_seed, freeze_json, select_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--initial-states", type=int, nargs="+", default=[41])
    parser.add_argument("--seeds", type=int, nargs="+", default=[701])
    parser.add_argument("--arms", choices=list(ARMS), nargs="+", default=["native", "random4", "value4", "future_search4", "action_search4", "value4_wrist"])
    parser.add_argument("--max-policy-steps", type=int, default=520)
    parser.add_argument("--max-hours", type=float, default=6.5)
    parser.add_argument("--intervention-queries", type=int, default=-1,
                        help="-1 intervenes at every query; 1 tests a first-chunk intervention.")
    parser.add_argument("--vision-model", default="gpt-4.1-mini-2025-04-14")
    parser.add_argument("--max-vision-requests", type=int, default=2000)
    parser.add_argument("--drawer-critic", type=Path)
    parser.add_argument("--drawer-reference", type=Path)
    parser.add_argument("--drawer-cache", type=Path)
    parser.add_argument("--drawer-model", default='gpt-5.4-mini-2026-03-17')
    parser.add_argument("--max-drawer-requests", type=int, default=2600)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.max_policy_steps < 1 or args.max_hours <= 0 or args.intervention_queries < -1:
        parser.error("invalid episode or time limit")
    started = time.time()
    deadline = started + args.max_hours * 3600
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config["output_dir"] = str(args.output_dir)
    config['drawer_critic'] = str(args.drawer_critic) if args.drawer_critic else None
    config['drawer_critic_sha256'] = hashlib.sha256(args.drawer_critic.read_bytes()).hexdigest() if args.drawer_critic else None
    if any(ARMS[name].scorer == 'drawer' for name in args.arms) and (
            not all([args.drawer_critic, args.drawer_reference, args.drawer_cache])
            or args.suite != 'libero_10' or args.task_ids != [3]):
        parser.error('drawer scorer requires weights and LIBERO-10 task 3 only')
    config['drawer_reference_sha256'] = hashlib.sha256(args.drawer_reference.read_bytes()).hexdigest() if args.drawer_reference else None
    config["arm_definitions"] = arm_manifest(args.arms)
    config["scope"] = "exploratory capability campaign; prospective outcome-blind ranking"
    config["success_definition"] = "LIBERO environment.check_success; timeouts are failures"
    config["source_sha256"] = {
        str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__).resolve(), *sorted((Path(__file__).resolve().parents[1] / "src/imagined_future").glob("capability*.py")),
                  Path(__file__).resolve().parents[1] / "src/imagined_future/future_ranker.py",
                  Path(__file__).resolve().parents[1] / "src/imagined_future/drawer_ranker.py",
                  Path(__file__).resolve().parents[1] / "src/imagined_future/drawer_visual_critic.py"]
    }
    manifest = args.output_dir / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise RuntimeError("existing protocol differs; use a new output directory")
    else:
        freeze_json(manifest, config)

    from libero.libero import benchmark
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_model, init_t5_text_embeddings_cache, load_dataset_stats, unnormalize_actions,
    )
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation
    from imagined_future.branching import state_digest
    from imagined_future.capability_policy import CapabilityPolicy
    from imagined_future.cosmos_config import libero_policy_config
    from imagined_future.future_ranker import VisionFutureRanker
    from imagined_future.libero_semantics import goal_predicate_snapshot
    from imagined_future.model_patch import defer_hf_config_checkpoint_resolution

    cfg = libero_policy_config(args.suite, unnormalize_actions=False)
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    with defer_hf_config_checkpoint_resolution():
        model, _ = get_model(cfg)
    policy = CapabilityPolicy(cfg, model, stats)
    ranker = VisionFutureRanker(model=args.vision_model, max_requests=args.max_vision_requests)
    from imagined_future.drawer_visual_critic import DrawerHybridCritic, DrawerVisualCritic
    from imagined_future.drawer_ranker import DrawerGoalRanker
    drawer_critic = (DrawerHybridCritic(DrawerVisualCritic(args.drawer_critic),
                    DrawerGoalRanker(cache_dir=args.drawer_cache, max_requests=args.max_drawer_requests,
                                     reference_path=args.drawer_reference, model=args.drawer_model))
                     if args.drawer_critic else None)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    dummy = get_libero_dummy_action("cosmos")
    print("CAPABILITY_MODEL_READY", flush=True)
    initial_digests = {}

    for initial_index in args.initial_states:
        for seed in args.seeds:
            for task_id in args.task_ids:
                task = suite.get_task(task_id)
                initial_state = np.asarray(suite.get_task_init_states(task_id)[initial_index]).copy()
                # The schedule is independent of observed intervention results.
                arm_order = np.random.default_rng(derived_seed(task_id, initial_index, seed, 97)).permutation(args.arms)
                for arm_name in arm_order:
                    if time.time() >= deadline:
                        print("CAPABILITY_DEADLINE", flush=True)
                        return
                    arm = ARMS[str(arm_name)]
                    episode_id = f"task{task_id}_init{initial_index}_seed{seed}_{arm.name}"
                    output = args.output_dir / episode_id
                    if (output / "summary.json").exists():
                        continue
                    if output.exists():
                        output.rename(output.with_name(output.name + f".interrupted_{time.time_ns()}"))
                    output.mkdir()
                    environment = None
                    episode_start = time.time()
                    record = {
                        "task_id": task_id, "initial_state_index": initial_index, "seed": seed,
                        "arm": arm.name, "arm_definition": asdict(arm), "instruction": task.language,
                        "status": "running", "hostname": platform.node(),
                        "started_at_unix": episode_start, "policy_steps": 0, "queries": 0,
                    }
                    calls_before = policy.inference_calls
                    print("CAPABILITY_EPISODE_START " + episode_id, flush=True)
                    try:
                        environment, _ = get_libero_env(task, "cosmos", resolution=256)
                        environment.reset()
                        raw = environment.set_init_state(initial_state.copy())
                        for _ in range(10):
                            raw, _, done, _ = environment.step(dummy)
                            if done:
                                raise RuntimeError("task completed during warmup")
                        digest = state_digest(environment.get_sim_state())
                        key = (task_id, initial_index)
                        if key in initial_digests and initial_digests[key] != digest:
                            raise RuntimeError("initial physical state differs across arms")
                        initial_digests[key] = digest
                        record["initial_state_digest"] = digest
                        np.savez_compressed(output / "initial_state.npz", state=initial_state,
                                            warmed_state=np.asarray(environment.get_sim_state()))
                        success, terminated = False, False
                        observed_history = []
                        while record["policy_steps"] < args.max_policy_steps and not (success or terminated):
                            if time.time() >= deadline:
                                raise TimeoutError("campaign deadline reached mid-episode")
                            query = record["queries"]
                            query_dir = output / f"query_{query:03d}"
                            query_dir.mkdir()
                            observation = prepare_observation(raw, 256, cfg.flip_images)
                            observation['history_primary'] = observed_history[-4:]
                            base_seed = derived_seed(task_id, initial_index, seed, query, 101)
                            active_arm = arm if args.intervention_queries == -1 or query < args.intervention_queries else ARMS["native"]
                            candidates = policy.candidates(observation, task.language, base_seed=base_seed,
                                                           count=active_arm.candidates, noise_scope=active_arm.noise_scope)
                            values = [float(c["value_prediction"]) for c in candidates]
                            scores = values
                            rank_record = None
                            if active_arm.scorer.startswith("vision"):
                                rank_record = ranker.rank(observation, [c["future_image_predictions"] for c in candidates],
                                                          task.language, seed=derived_seed(base_seed, 17), output_dir=query_dir)
                                scores = rank_record["progress" if active_arm.scorer == "vision" else "feasible_progress"]
                            elif active_arm.scorer == 'drawer':
                                rank_record = drawer_critic.rank(observation, [c['future_image_predictions'] for c in candidates],
                                                                 task.language, seed=derived_seed(base_seed,17), output_dir=query_dir)
                                scores = rank_record['scores']
                            selected = select_candidate(scores, random_seed=derived_seed(base_seed, 19),
                                                        random=active_arm.scorer == "random")
                            selection = {"query": query, "policy_step": record["policy_steps"], "base_seed": base_seed,
                                         "active_arm": asdict(active_arm), "predicted_values": values, "scores": scores,
                                         "selected": selected, "ranker": rank_record, "selected_at_unix": time.time(),
                                         "transplant_source_index": 0 if active_arm.transfer == "self" else selected,
                                         "candidate_noise_audits": [c.get("capability_noise_audit") for c in candidates]}
                            selection_hash = freeze_json(query_dir / "selection.json", selection)
                            observed_history.append(np.asarray(observation['primary_image']).copy())
                            prediction_arrays = {
                                "candidate_actions": np.stack([np.asarray(c["actions"]) for c in candidates]),
                                "predicted_primary": np.stack([np.asarray(c["future_image_predictions"]["future_image"]) for c in candidates]),
                                "predicted_wrist": np.stack([np.asarray(c["future_image_predictions"]["future_wrist_image"]) for c in candidates]),
                                "current_primary": np.asarray(observation["primary_image"]),
                                "current_wrist": np.asarray(observation["wrist_image"]),
                            }
                            result = policy.apply_intervention(observation, task.language, candidates, selected,
                                                               seed=base_seed, arm=active_arm)
                            normalized_actions = np.asarray(result["actions"])
                            if not np.isfinite(normalized_actions).all():
                                raise ValueError("model produced nonfinite actions")
                            actions = unnormalize_actions(normalized_actions.copy(), stats)
                            np.savez_compressed(query_dir / "predictions.npz", **prediction_arrays,
                                                selected_actions=normalized_actions, environment_actions=actions)
                            execution = {"selection_sha256": selection_hash, "started_at_unix": time.time(),
                                         "clamp": result.get("capability_clamp"),
                                         "attention": result.get("capability_attention"), "executed_steps": 0}
                            del candidates, result, prediction_arrays
                            executed_frames = [np.asarray(observation["primary_image"], dtype=np.uint8)]
                            for action in actions:
                                if record["policy_steps"] >= args.max_policy_steps:
                                    break
                                raw, _, done, _ = environment.step(action.tolist())
                                record["policy_steps"] += 1
                                execution["executed_steps"] += 1
                                if execution["executed_steps"] % 4 == 0:
                                    shown = prepare_observation(raw, 256, cfg.flip_images)
                                    executed_frames.append(np.asarray(shown["primary_image"], dtype=np.uint8))
                                success = bool(environment.check_success())
                                terminated = bool(done) and not success
                                if success or terminated:
                                    break
                            record["queries"] += 1
                            execution.update(success=success, terminated=terminated,
                                             endpoint=goal_predicate_snapshot(environment))
                            endpoint = prepare_observation(raw, 256, cfg.flip_images)
                            np.savez_compressed(query_dir / "execution.npz",
                                                primary_frames=np.stack(executed_frames), frame_stride=4,
                                                endpoint_primary=np.asarray(endpoint["primary_image"]),
                                                endpoint_wrist=np.asarray(endpoint["wrist_image"]),
                                                endpoint_proprio=np.asarray(endpoint["proprio"]))
                            freeze_json(query_dir / "execution.json", execution)
                            print("CAPABILITY_QUERY " + json.dumps({"episode": episode_id, "query": query,
                                  "selected": selected, "values": values, "success": success}), flush=True)
                            if args.smoke_only:
                                break
                        record.update(status="smoke" if args.smoke_only else "complete", success=success,
                                      terminated=terminated, timed_out=not (success or terminated),
                                      final_predicates=goal_predicate_snapshot(environment))
                    except Exception as error:
                        record.update(status="error", error_type=type(error).__name__, error=str(error))
                        (output / "traceback.txt").write_text(traceback.format_exc())
                        print(traceback.format_exc(), flush=True)
                    finally:
                        if environment is not None:
                            environment.close()
                    record.update(elapsed_seconds=time.time()-episode_start,
                                  inference_calls=policy.inference_calls-calls_before)
                    freeze_json(output / "summary.json", record)
                    print("CAPABILITY_EPISODE_END " + json.dumps(record), flush=True)
    freeze_json(args.output_dir / f"completed_{time.time_ns()}.json", {
        "elapsed_seconds": time.time()-started, "inference_calls": policy.inference_calls,
        "vision_requests": ranker.requests,
    })


if __name__ == "__main__":
    main()
