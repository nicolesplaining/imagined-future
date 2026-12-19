"""Future-guided candidate search using the released Cosmos Policy API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from imagined_future.capability import derived_seed
from imagined_future.frames import LatentFrameGroups, future_frame_modalities
from imagined_future.interventions import _sigma_view, replace_frames, resample_frames
from imagined_future.model_patch import transform_model_initial_noise, transform_model_x0_factory


@dataclass
class ScheduledFutureClamp:
    target: torch.Tensor
    noise: torch.Tensor
    frames: tuple[int, ...]
    strength: float = 1.0
    active_calls: tuple[int, ...] | None = None
    calls: list[float] = field(default_factory=list)
    applied_calls: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not 0 <= self.strength <= 1 or not self.frames:
            raise ValueError("invalid clamp strength or frame indices")
        if self.target.shape != self.noise.shape or self.target.ndim != 5:
            raise ValueError("target and noise must have the same five-dimensional shape")

    def mix(self, original, target):
        if self.strength == 0:
            return original
        replacement = target if self.strength == 1 else original.lerp(target, self.strength)
        return replace_frames(original, replacement, self.frames)

    def wrap(self, function):
        def evaluate(noisy, sigma):
            index = len(self.calls)
            self.calls.append(float(sigma.detach().float().mean().cpu()))
            if self.strength == 0 or (self.active_calls is not None and index not in self.active_calls):
                return function(noisy, sigma)
            self.applied_calls.append(index)
            supplied = self.mix(noisy, self.target + _sigma_view(sigma, noisy) * self.noise)
            prediction = function(supplied, sigma)
            return self.mix(prediction, self.target)
        return evaluate


class CapabilityPolicy:
    def __init__(self, cfg, model, dataset_stats):
        from cosmos_policy.experiments.robot.cosmos_utils import get_action
        self.cfg, self.model, self.dataset_stats = cfg, model, dataset_stats
        self.get_action = get_action
        self.inference_calls = 0

    def predict(self, observation, instruction, seed):
        self.inference_calls += 1
        return self.get_action(
            cfg=self.cfg, model=self.model, dataset_stats=self.dataset_stats,
            obs=observation, task_label_or_embedding=instruction, seed=seed,
            randomize_seed=False, num_denoising_steps_action=self.cfg.num_denoising_steps_action,
            generate_future_state_and_value_in_parallel=True,
        )

    def candidates(self, observation, instruction, *, base_seed, count, noise_scope):
        first = self.predict(observation, instruction, base_seed)
        results = [first]
        groups = LatentFrameGroups.from_batch(first["data_batch"])
        for index in range(1, count):
            candidate_seed = derived_seed(base_seed, index, 11)
            if noise_scope == "all":
                result = self.predict(observation, instruction, candidate_seed)
            else:
                frames = groups.future if noise_scope == "future" else groups.action
                audit = {}
                def transform(initial, batch, *, _seed=candidate_seed):
                    if LatentFrameGroups.from_batch(batch) != groups:
                        raise RuntimeError("candidate latent layout changed")
                    changed = resample_frames(initial, frames, seed=_seed,
                                              standard_deviation=float(self.model.sde.sigma_max))
                    untouched = sorted(set(range(initial.shape[2])) - set(frames))
                    error = float((changed[:, :, untouched] - initial[:, :, untouched]).abs().max().cpu())
                    if error != 0:
                        raise RuntimeError("candidate search changed an unselected noise coordinate")
                    audit.update(noise_scope=noise_scope, changed_frames=list(frames),
                                 maximum_nonselected_noise_error=error, noise_seed=_seed)
                    return changed
                with transform_model_initial_noise(self.model, transform):
                    result = self.predict(observation, instruction, base_seed)
                result["capability_noise_audit"] = audit
            results.append(result)
        return results

    def gate_attention(self, observation, instruction, reference, *, seed, scope, gate, layer=27,
                       generation=None, identity_actions=None):
        from imagined_future.attention_ablation import restrict_future_to_action_attention
        groups = LatentFrameGroups.from_batch(reference["data_batch"])
        frames = groups.future
        if scope == "current":
            frames = groups.current
        elif scope == "random":
            count = int(reference["generated_latent"].shape[2])
            choices = sorted(set(range(count)) - set(groups.action) - set(groups.future))
            frames = tuple(sorted(np.random.default_rng(431).choice(choices, len(groups.future), replace=False).tolist()))
        if len(frames) != len(groups.future):
            raise RuntimeError("attention control must replace an equal number of frames")
        with restrict_future_to_action_attention(
            [self.model.net.blocks[layer]], action_frames=groups.action, future_frames=frames,
            exclude_future_keys=scope != "identity", gate=gate, block_ids=[layer],
        ) as audit:
            result = self.predict(observation, instruction, seed) if generation is None else generation()
        error = float(np.abs(np.asarray(result["actions"]) - np.asarray(reference["actions"])).max())
        expected = reference["actions"] if identity_actions is None else identity_actions
        identity_error = float(np.abs(np.asarray(result["actions"]) - np.asarray(expected)).max()) if scope == "identity" else None
        if scope == "identity" and identity_error != 0:
            raise RuntimeError(f"all-key attention identity changed actions: {identity_error}")
        result["capability_attention"] = {
            "layer": layer, "scope": scope, "gate": gate, "frames": list(frames),
            "calls_by_block": audit.calls_by_block, "action_maximum_absolute_change": error,
            "identity_action_maximum_error": identity_error,
        }
        return result

    def apply_intervention(self, observation, instruction, candidates, selected, *, seed, arm):
        """Compose content and pathway interventions in the same model evaluation."""
        recipient = candidates[0]
        if arm.transfer == "none":
            if arm.attention_scope == "none":
                return candidates[selected]
            return self.gate_attention(observation, instruction, recipient, seed=seed,
                                       scope=arm.attention_scope, gate=arm.attention_gate)
        donor = recipient if arm.transfer == "self" else candidates[selected]

        def generate():
            return self.transplant(observation, instruction, recipient, donor, seed=seed,
                                   modality=arm.transfer, strength=arm.strength, active_calls=arm.active_calls)

        if arm.attention_scope == "none":
            return generate()
        identity_actions = np.asarray(generate()["actions"]).copy() if arm.attention_scope == "identity" else None
        return self.gate_attention(observation, instruction, recipient, seed=seed,
                                   scope=arm.attention_scope, gate=arm.attention_gate,
                                   generation=generate, identity_actions=identity_actions)

    def transplant(self, observation, instruction, recipient, donor, *, seed, modality,
                   strength=1.0, active_calls=None):
        groups = LatentFrameGroups.from_batch(recipient["data_batch"])
        modalities = future_frame_modalities(recipient["data_batch"])
        frames = groups.future if modality in {"all", "self"} else modalities[modality]
        if not set(frames) <= set(groups.future):
            raise RuntimeError("transplant escaped future positions")
        target = donor["generated_latent"].detach().clone()
        noise = torch.zeros_like(target)
        clamp = ScheduledFutureClamp(target, noise, tuple(frames), strength, active_calls)

        def initial_transform(initial, batch):
            if LatentFrameGroups.from_batch(batch) != groups:
                raise RuntimeError("transplant latent layout changed")
            # Preserve the recipient's actual initial noise, including at future positions.
            clamp.noise = initial / float(self.model.sde.sigma_max)
            if active_calls is not None and 0 not in active_calls:
                return initial
            return clamp.mix(initial, target + float(self.model.sde.sigma_max) * clamp.noise)

        with transform_model_initial_noise(self.model, initial_transform):
            with transform_model_x0_factory(self.model, clamp.wrap):
                result = self.predict(observation, instruction, seed)
        if strength and active_calls is not None and not set(active_calls) <= set(range(len(clamp.calls))):
            raise RuntimeError("requested a denoising call that did not occur")
        result["capability_clamp"] = {
            "frames": list(frames), "strength": strength,
            "sigmas": clamp.calls, "applied_calls": clamp.applied_calls,
            "action_l2_from_recipient": float(np.linalg.norm(
                np.asarray(result["actions"]) - np.asarray(recipient["actions"]))),
            "action_l2_to_donor": float(np.linalg.norm(
                np.asarray(result["actions"]) - np.asarray(donor["actions"]))),
        }
        return result
