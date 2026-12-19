import pytest
import torch

from imagined_future.capability_policy import ScheduledFutureClamp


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
