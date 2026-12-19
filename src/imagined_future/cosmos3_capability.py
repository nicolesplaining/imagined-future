"""Prospective video selection and first-chunk future transfer in RoboLab."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from imagined_future.capability import derived_seed, freeze_json, select_candidate
from imagined_future.future_ranker import VisionFutureRanker

VIDEO_PROMPT = """Evaluate alternative PREDICTED robot videos for the stated task.
The first row is the CURRENT scene. Each following row is one candidate future,
with frames 8, 16, and 32 from left to right. Every frame contains a wrist camera
on top and two exterior cameras below. These are imagined videos, not executions.
Score each candidate using only visible evidence:
progress: 0-100, task progress including approach, grasp, alignment, placement,
and preservation of completed goals; use the instruction's object relationships.
feasibility: 0-100, plausible continuity from the current scene, coherent object
identity and robot motion, without teleportation or impossible interactions.
Do not equate motion or image quality with success. If ambiguous, score similarly.
Return JSON with only a candidates list: integer id, progress, feasibility.
Task: """


def video_montage(current, videos, order):
    current, videos = np.asarray(current), np.asarray(videos)
    if current.shape != (540, 640, 3) or videos.ndim != 5 or videos.shape[1] != 33 or videos.shape[-1] != 3:
        raise ValueError("expected current RoboLab three-view image and 33-frame predicted videos")
    if current.dtype != np.uint8 or videos.dtype != np.uint8:
        raise ValueError("video pixels must be uint8")
    canvas = Image.new("RGB", (960, 294 * (len(order) + 1)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "CURRENT scene", fill="black")
    canvas.paste(Image.fromarray(current).resize((320, 270)), (0, 24))
    for row, candidate in enumerate(order, start=1):
        y = row * 294
        draw.text((4, y + 5), f"Candidate {row - 1}: frame 8 | frame 16 | frame 32", fill="black")
        for column, frame in enumerate((8, 16, 32)):
            canvas.paste(ImageOps.contain(Image.fromarray(videos[int(candidate), frame]), (320, 270)),
                         (column * 320, y + 24))
    return canvas


def choose_video_candidates(scores, actions, *, seed):
    """No executed outcomes or privileged simulator variables enter selection."""
    progress = np.asarray(scores["progress"], dtype=float)
    feasible = np.asarray(scores["feasible_progress"], dtype=float)
    actions = np.asarray(actions, dtype=float)
    if actions.ndim != 3 or len(actions) != len(progress) or feasible.shape != progress.shape:
        raise ValueError("inconsistent candidate dimensions")
    if not np.isfinite(actions).all():
        raise ValueError("nonfinite candidate action")
    medoid = -np.linalg.norm(actions[:, None] - actions[None, :], axis=(2, 3)).mean(axis=1)
    return {name: select_candidate(values, random_seed=derived_seed(seed, stream), random=name == "random")
            for stream, (name, values) in enumerate([
                ("progress", progress), ("feasible", feasible), ("random", progress), ("action_medoid", medoid)])}


def serializable(value):
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items() if key != "video"}
    if isinstance(value, (tuple, list)):
        return [serializable(item) for item in value]
    return value


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def run_prospective_capability(*, args, get_env, restore, pack, client, branch_state,
                               initial_request, instruction, study_id, environment_seed,
                               restore_audit, progress):
    """Freeze all selections, then roll each first action to native task completion."""
    import torch

    root = args.output_dir
    seeds = list(map(int, args.branch_seeds))
    recipient_seed = int(args.capability_recipient_seed)
    if recipient_seed in seeds or len(seeds) < 2:
        raise ValueError("use at least two candidates and a separate recipient seed")
    if (root / "protocol.json").exists():
        raise FileExistsError("use a new study directory; a server restart changes the process block")
    freeze_json(root / "protocol.json", {
        "scope": "Prospective, exploratory one-time predicted-video selection; full native closed-loop continuation",
        "task": args.task, "task_id": args.capability_task_id, "environment_seed": environment_seed,
        "branch_step": args.branch_step, "candidate_seeds": seeds, "recipient_seed": recipient_seed,
        "continuation_seeds": args.continuation_seeds, "max_steps": args.selection_max_steps,
        "ranker_model": "gpt-4.1-mini-2025-04-14", "ranker_prompt": VIDEO_PROMPT + instruction,
        "selection": "progress, progress times feasibility, random, action-only medoid; random tie breaking",
        "primary_comparisons": ["selected direct minus mean candidate success", "selected transfer minus random transfer",
                                "selected transfer minus selected direct", "selected direct minus action medoid"],
        "intervention": "full predicted-future clamp at first query only; subsequent native inference",
        "outcome": "RoboLab task success termination; timeout or cap is failure; errors excluded and retained",
        "execution_order": "fixed seeded permutation of arm/continuation pairs, before outcomes",
        "randomization_coordinates": "environment seed, task id, fixed independent stream id",
        "task_selection": "six prior paper tasks at environment seed 101, without donor separation screening",
        "restore_audit": restore_audit, "smoke": args.capability_smoke, "created_at_unix": time.time(),
    })
    arrays = {key: value for key, value in initial_request.items() if isinstance(value, np.ndarray)}
    save_npz(root / "initial_request.npz", **arrays)
    freeze_json(root / "initial_request.json", {key: serializable(value) for key, value in initial_request.items()
                                               if not isinstance(value, np.ndarray)})
    responses = []
    for seed in [*seeds, recipient_seed]:
        request = dict(initial_request, research_mode="native", research_seed=seed,
                       research_id=f"{study_id}-candidate-{seed}", research_return_video=True)
        responses.append(client.client.infer(request))
        progress("prospective_candidate_generated", seed=seed)
    state_hashes = {response["research_state_hash"] for response in responses}
    if len(state_hashes) != 1:
        raise RuntimeError("candidate observations differ")
    repeated = client.client.infer(dict(initial_request, research_mode="native", research_seed=recipient_seed,
                                       research_id=f"{study_id}-recipient-repeat"))
    repeat_error = float(np.max(np.abs(np.asarray(repeated["action"]) - np.asarray(responses[-1]["action"]))))
    repeat_audit = {"action_maximum_absolute_error": repeat_error,
                    "same_future_hash": repeated["research_future_hash"] == responses[-1]["research_future_hash"],
                    "same_state_hash": repeated["research_state_hash"] == responses[-1]["research_state_hash"]}
    freeze_json(root / "repeat_audit.json", repeat_audit)
    if repeat_error != 0 or not repeat_audit["same_future_hash"] or not repeat_audit["same_state_hash"]:
        raise RuntimeError("fixed-state native repeated inference is not exact")
    actions = np.stack([np.asarray(response["action"], dtype=np.float32) for response in responses[:-1]])
    videos = np.stack([response["video"] for response in responses[:-1]])
    save_npz(root / "candidates.npz", actions=actions, predicted_videos=videos,
             recipient_action=responses[-1]["action"], recipient_predicted_video=responses[-1]["video"])
    freeze_json(root / "candidate_metadata.json", serializable(responses))
    order = np.random.default_rng(derived_seed(environment_seed, args.capability_task_id, 1501)).permutation(len(seeds))
    montage = video_montage(initial_request["observation/image"], videos, order)
    ranker = VisionFutureRanker(max_requests=3)
    scores = ranker.rank_montage(montage, order, VIDEO_PROMPT + instruction, output_dir=root / "ranker")
    choices = choose_video_candidates(scores, actions, seed=derived_seed(environment_seed, args.capability_task_id, 1503))
    selection = {"choices": choices, "scores": scores, "frozen_at_unix": time.time(),
                 "candidate_seeds": seeds, "state_hash": next(iter(state_hashes)),
                 "executed_candidate_outcomes_seen": False}
    selection_sha = freeze_json(root / "selection.json", selection)
    progress("prospective_choices_frozen", choices=choices)

    first_chunks = {f"candidate_{index}": action for index, action in enumerate(actions)}
    first_chunks["native"] = np.asarray(responses[-1]["action"], dtype=np.float32)
    intervention_metadata = {}
    recipient_id = responses[-1]["research_id"]
    for name, source in [("self_clamp", None), *[(f"{name}_transfer", choices[name])
                                                for name in ("progress", "feasible", "random")]]:
        request = dict(initial_request, research_mode="self" if source is None else "donor",
                       research_id=f"{study_id}-{name}", research_seed=recipient_seed,
                       research_recipient_id=recipient_id,
                       research_donor_id=recipient_id if source is None else responses[source]["research_id"])
        response = client.client.infer(request)
        if any(float(response[key]) != 0 for key in ["research_maximum_action_input_error", "research_maximum_action_output_error"]):
            raise RuntimeError("future clamp altered action coordinates directly")
        first_chunks[name] = np.asarray(response["action"], dtype=np.float32)
        if not np.isfinite(first_chunks[name]).all():
            raise ValueError("nonfinite intervened action")
        intervention_metadata[name] = serializable(response)
    # Self clamping is a control, not assumed to be a mathematical no-op.
    intervention_metadata["self_clamp_action_max_error"] = float(np.max(np.abs(first_chunks["native"] - first_chunks["self_clamp"])))
    intervention_metadata["undefined_diagnostics"] = "Undefined projections, including a self-donor zero denominator, are recorded as null; actions must be finite."
    save_npz(root / "first_chunks.npz", **first_chunks)
    freeze_json(root / "intervention_metadata.json", intervention_metadata)
    jobs = [(name, int(seed)) for name in first_chunks for seed in args.continuation_seeds]
    if args.capability_smoke:
        jobs = [("native", int(args.continuation_seeds[0])), ("progress_transfer", int(args.continuation_seeds[0]))]
    generator = np.random.default_rng(derived_seed(environment_seed, args.capability_task_id, 1507))
    jobs = [jobs[index] for index in generator.permutation(len(jobs))]
    freeze_json(root / "execution_plan.json", {"jobs": jobs, "selection_sha256": selection_sha})
    completed = []
    for name, continuation in jobs:
        if time.time() >= args.capability_deadline_unix:
            break
        folder = root / f"task{args.capability_task_id}_init{environment_seed}_seed{continuation}_{name}"
        folder.mkdir()
        started = time.time()
        steps = queries = 0
        base = {"task_id": args.capability_task_id, "task": args.task, "initial_state_index": environment_seed,
                "seed": continuation, "arm": name, "selection_sha256": selection_sha}
        try:
            observation, _ = restore(branch_state)
            env = get_env()
            action = first_chunks[name]
            done = success = truncated = capped = False
            while not done:
                if time.time() >= args.capability_deadline_unix:
                    raise TimeoutError("campaign deadline reached; incomplete episode excluded")
                query = folder / f"query_{queries:03d}"
                query.mkdir()
                query_selection = {"arm": name, "query": queries, "selection_sha256": selection_sha,
                                   "chosen_at_unix": time.time(), "continuation_seed": continuation}
                freeze_json(query / "selection.json", query_selection)
                save_npz(query / "predictions.npz", action=action,
                         current_image=np.asarray(initial_request["observation/image"] if queries == 0 else pack(observation)["observation/image"]))
                chunk = client._postprocess_chunk(action)
                frames, frame_steps, executed = [], [], []
                execution_started = time.time()
                for step_action in chunk:
                    tensor = torch.from_numpy(step_action).unsqueeze(0).to(device=env.device, dtype=torch.float32)
                    observation, _reward, term, trunc, _info = env.step(tensor)
                    steps += 1
                    executed.append(step_action)
                    terminated, truncated = bool(term[0].item()), bool(trunc[0].item())
                    # Terminal observations can already be reset by Isaac Lab.
                    if not (terminated or truncated) and (steps % 4 == 0):
                        frames.append(np.asarray(Image.fromarray(np.asarray(pack(observation)["observation/image"]))
                                                 .resize((320, 270))))
                        frame_steps.append(steps)
                    success = terminated and not truncated
                    capped = steps >= (32 if args.capability_smoke else args.selection_max_steps)
                    done = terminated or truncated or capped
                    if done:
                        break
                save_npz(query / "execution.npz", actions=np.asarray(executed), frames=np.asarray(frames, dtype=np.uint8),
                         frame_steps=np.asarray(frame_steps, dtype=np.int64))
                freeze_json(query / "execution.json", {"started_at_unix": execution_started, "steps": len(executed),
                                                       "total_steps": steps, "success": success, "truncated": truncated,
                                                       "capped": capped, "terminal_reset_frame_omitted": True})
                queries += 1
                if not done:
                    request = dict(pack(observation), research_mode="native", research_seed=continuation,
                                   research_id=f"{study_id}-{name}-c{continuation}-q{queries}")
                    response = client.client.infer(request)
                    action = np.asarray(response["action"], dtype=np.float32)
                    freeze_json(query / "next_response.json", serializable(response))
            summary = dict(base, status="smoke" if args.capability_smoke else "complete", success=success,
                           policy_steps=steps, queries=queries, truncated=truncated, capped=capped,
                           elapsed_seconds=time.time() - started, completed_at_unix=time.time())
        except Exception as error:
            summary = dict(base, status="error", error_type=type(error).__name__, error=str(error),
                           policy_steps=steps, queries=queries, completed_at_unix=time.time())
        freeze_json(folder / "summary.json", summary)
        completed.append(summary)
        progress("prospective_episode_finished", arm=name, continuation=continuation, status=summary["status"],
                 success=summary.get("success"), steps=steps)
        if summary["status"] == "error":
            # An unhealthy simulator/server must not manufacture a run of failures.
            break
    freeze_json(root / "summary.json", {"scope": "Cosmos 3 prospective video-selection capability study",
                "task": args.task, "environment_seed": environment_seed, "episodes": completed,
                "expected_episodes": len(jobs), "selection_sha256": selection_sha,
                "finished_at_unix": time.time()})
