"""Requests the scope check must refuse, and requests it must route."""

import pytest

from ngsolve_agent.agent_cli import _classify_request

_POISSON = "poisson_unit_square_smooth"
_STOKES = "ngsolve_tutorial_stokes_flow_around_cylinder"


@pytest.mark.parametrize(
    "prompt",
    [
        "Solve the Maxwell eigenproblem on the unit square.",
        "Solve linear elasticity on a cantilever beam.",
        "Solve the heat equation on the unit square.",
        "Solve the Helmholtz equation on the unit square.",
        "Solve the wave equation on the unit square with Poisson boundary data.",
        "Solve Poisson on the unit square and Stokes flow around a cylinder.",
        "Solve Poisson on an L-shaped domain.",
        "Solve the Poisson equation on a 3D cube.",
        "Solve Stokes flow in a straight pipe.",
        "Hello, what can you do?",
        "",
    ],
)
def test_scope_check_refuses_unsupported_requests(prompt: str) -> None:
    assert _classify_request(prompt) is None


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("SOLVE POISSON ON THE UNIT SQUARE.", _POISSON),
        ("Solve Poisson on [0, 1]^2 with h=0.1.", _POISSON),
        ("Solve Poisson on [0.0,1.0]\u00b2.", _POISSON),
        ("Solve Stokes flow around a cylinder.", _STOKES),
    ],
)
def test_scope_check_routes_supported_spellings(prompt: str, expected: str) -> None:
    assert _classify_request(prompt) == expected


@pytest.mark.xfail(
    reason="Known gap: the keyword filter accepts these, but the solver would silently "
    "solve the fixed Dirichlet problem instead of the one that was asked for.",
    strict=False,
)
@pytest.mark.parametrize(
    "prompt",
    [
        "Solve Poisson on the unit square with Neumann boundary conditions on all sides.",
        "Solve Poisson on the unit square with mixed Dirichlet and Neumann boundary conditions.",
        "Solve Poisson on the unit square with a variable coefficient.",
    ],
)
def test_scope_check_should_refuse_other_variants_of_poisson(prompt: str) -> None:
    assert _classify_request(prompt) is None
