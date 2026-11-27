"""The Poisson solver must converge at the theoretical rate, not just pass a loose threshold."""

import math

import pytest

from ngsolve_agent.fem_solver import solve_poisson
from ngsolve_agent.schemas import PoissonTask

_SIZES = (0.4, 0.2, 0.1)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_poisson_l2_error_converges_at_the_expected_rate(order: int, tmp_path) -> None:
    errors = []
    for size in _SIZES:
        task = PoissonTask(maxh=size, order=order, grid_samples=32)
        metrics, _plot = solve_poisson(task, tmp_path / f"order{order}_h{size}")
        errors.append(metrics.l2_error)

    assert errors[0] > errors[1] > errors[2]
    # Overall rate from the coarsest to the finest mesh. Theory for the L2 error is order + 1;
    # the meshes are unstructured, so a small tolerance is allowed.
    rate = math.log(errors[0] / errors[2]) / math.log(_SIZES[0] / _SIZES[2])
    assert rate >= order + 1 - 0.3, f"observed rate {rate:.2f} for order {order}"
