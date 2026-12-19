import pytest
import torch
import numpy as np

from imagined_future.capability import ARMS
from imagined_future.capability_policy import CapabilityPolicy, ScheduledFutureClamp


def test_zero_strength_is_exact_native_computation():
    x = torch.randn(1, 2, 5, 3, 3)
    target, noise = torch.randn_like(x), torch.randn_like(x)
    clamp = ScheduledFutureClamp(target, noise, (2, 3), strength=0)
    observed = []
    def native(value, _sigma):
        observed.append(value)
        return value * 1.3
    actual = clamp.wrap(native)(x, torch.tensor([2.0]))
    assert observed[0] is x
    assert torch.equal(actual, native(x, None))
    assert clamp.applied_calls == []


def test_single_call_is_released_and_nonfuture_coordinates_are_preserved():
    x = torch.zeros(1, 1, 5, 1, 1)
    target = torch.full_like(x, 2.0)
    noise = torch.full_like(x, 3.0)
    seen = []
    def native(value, _sigma):
        seen.append(value.clone())
        return value + 7
    clamp = ScheduledFutureClamp(target, noise, (3,), active_calls=(1,))
    fn = clamp.wrap(native)
    first, second, third = [fn(x, torch.tensor([4.0])) for _ in range(3)]
    assert torch.equal(first, x + 7) and torch.equal(third, x + 7)
    assert seen[1][0, 0, 3, 0, 0].item() == 14
    assert second[0, 0, 3, 0, 0].item() == 2
    assert torch.equal(seen[1][:, :, (0, 1, 2, 4)], x[:, :, (0, 1, 2, 4)])
    assert torch.equal(second[:, :, (0, 1, 2, 4)], (x + 7)[:, :, (0, 1, 2, 4)])
    assert clamp.applied_calls == [1]


def test_half_strength_interpolates_input_and_output_only_at_future():
    x = torch.zeros(1, 1, 4, 1, 1)
    clamp = ScheduledFutureClamp(torch.full_like(x, 2), torch.full_like(x, 3), (2,), strength=.5)
    seen = []
    def native(value, sigma):
        seen.append(value)
        return value + 1
    result = clamp.wrap(native)(x, torch.tensor([4.0]))
    assert seen[0][0, 0, 2, 0, 0].item() == pytest.approx(7)
    assert result[0, 0, 2, 0, 0].item() == pytest.approx(5)
    assert result[0, 0, 0, 0, 0].item() == 1


def test_transplant_is_evaluated_inside_attention_intervention():
    policy = CapabilityPolicy.__new__(CapabilityPolicy)
    state = {"inside_gate": False, "transplants": 0}
    candidates = [{"actions": np.array([0.])}, {"actions": np.array([2.])}]

    def transplant(obs, instruction, recipient, donor, **kwargs):
        assert state["inside_gate"]
        assert recipient is candidates[0] and donor is candidates[1]
        state["transplants"] += 1
        return {"actions": np.array([1.]), "capability_clamp": {"frames": [3]}}

    def attention(obs, instruction, reference, *, generation, **kwargs):
        state["inside_gate"] = True
        result = generation()
        state["inside_gate"] = False
        return result

    policy.transplant, policy.gate_attention = transplant, attention
    result = policy.apply_intervention({}, "task", candidates, 1, seed=1,
                                        arm=ARMS["value4_wrist_future_block"])
    assert result["capability_clamp"]["frames"] == [3]
    assert state["transplants"] == 1


def test_composed_identity_uses_unblocked_transplant_as_its_reference():
    policy = CapabilityPolicy.__new__(CapabilityPolicy)
    candidates = [{"actions": np.array([0.])}, {"actions": np.array([2.])}]
    calls = []

    def transplant(*args, **kwargs):
        calls.append("transplant")
        return {"actions": np.array([1.])}

    def attention(*args, generation, identity_actions, **kwargs):
        np.testing.assert_array_equal(identity_actions, [1.])
        return generation()

    policy.transplant, policy.gate_attention = transplant, attention
    policy.apply_intervention({}, "task", candidates, 1, seed=1, arm=ARMS["value4_wrist_identity"])
    assert calls == ["transplant", "transplant"]


@pytest.mark.parametrize('name,frames', [
    ('native', ()), ('random2', ()), ('value2', ()),
    ('self_refine2', (3, 4, 5)), ('self_wrist2', (4,)), ('self_primary2', (5,)),
])
def test_self_refinement_budget_noise_pairing_and_exact_source_frames(monkeypatch, name, frames):
    """Exercise the real initial-noise and denoiser hooks with a coupled toy model."""
    from types import SimpleNamespace
    from imagined_future.capability import select_candidate

    batch = dict(current_proprio_latent_idx=0, current_image_latent_idx=1,
                 action_latent_idx=2, future_proprio_latent_idx=3,
                 future_wrist_image_latent_idx=4, future_image_latent_idx=5,
                 value_latent_idx=6)
    history = []

    def noise(model, data, *, seed, **kwargs):
        return torch.randn(1, 1, 7, 1, 1, generator=torch.Generator().manual_seed(seed)) * 4

    monkeypatch.setattr('imagined_future.model_patch.cosmos_initial_noise', noise)

    def factory(*args, **kwargs):
        def denoise(value, sigma):
            output = value * .1 + 1
            output[:, :, 2] += value[:, :, 3:6].sum(dim=2) * .2
            return output
        return denoise

    def generate(data, *, seed, x_sigma_max=None):
        initial = noise(model, data, seed=seed) if x_sigma_max is None else x_sigma_max
        denoise = model.get_x0_fn_from_batch(data)
        result = denoise(denoise(initial, torch.tensor([4.])), torch.tensor([1.]))
        history.append(dict(seed=seed, initial=initial.clone(), result=result.clone()))
        return result

    model = SimpleNamespace(sde=SimpleNamespace(sigma_max=4.),
                            get_x0_fn_from_batch=factory, generate_samples_from_batch=generate)
    policy = CapabilityPolicy.__new__(CapabilityPolicy)
    policy.model, policy.dataset_stats = model, {}
    policy.cfg, policy.inference_calls = SimpleNamespace(num_denoising_steps_action=2), 0

    def action(**kwargs):
        latent = model.generate_samples_from_batch(batch, seed=kwargs['seed'])
        return {'generated_latent': latent, 'data_batch': batch,
                'actions': latent[:, :, 2].numpy(), 'value_prediction': latent[:, :, 6].item()}

    policy.get_action = action
    arm = ARMS[name]
    candidates = policy.candidates({}, 'task', base_seed=71, count=arm.candidates, noise_scope=arm.noise_scope)
    chosen = select_candidate([c['value_prediction'] for c in candidates], random_seed=19,
                              random=arm.scorer == 'random')
    result = policy.apply_intervention({}, 'task', candidates, chosen, seed=71, arm=arm)
    assert policy.inference_calls == (1 if name == 'native' else 2)
    if frames:
        assert chosen == 0 and len(candidates) == 1
        assert [call['seed'] for call in history] == [71, 71]
        untouched = sorted(set(range(7)) - set(frames))
        torch.testing.assert_close(history[1]['initial'][:, :, untouched], history[0]['initial'][:, :, untouched])
        torch.testing.assert_close(history[1]['initial'][:, :, frames],
                                   history[0]['initial'][:, :, frames] + history[0]['result'][:, :, frames])
        torch.testing.assert_close(result['generated_latent'][:, :, frames], candidates[0]['generated_latent'][:, :, frames])
        assert result['capability_clamp']['frames'] == list(frames)
        assert result['capability_clamp']['applied_calls'] == [0, 1]
        assert not np.array_equal(result['actions'], candidates[0]['actions'])
    else:
        assert result is candidates[chosen]
    assert model.generate_samples_from_batch is generate and model.get_x0_fn_from_batch is factory
