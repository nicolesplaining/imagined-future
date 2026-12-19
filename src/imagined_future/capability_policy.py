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
                def transform(initial, batch, *, _seed=candidate_seed):
                    if LatentFrameGroups.from_batch(batch) != groups:
                        raise RuntimeError("candidate latent layout changed")
                    return resample_frames(initial, frames, seed=_seed,
                                           standard_deviation=float(self.model.sde.sigma_max))
                with transform_model_initial_noise(self.model, transform):
                    result = self.predict(observation, instruction, base_seed)
            results.append(result)
        return results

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
