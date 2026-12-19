# NGSolve Agent

A research prototype for comparing language-model workflows that configure and run
predefined finite-element simulations in NGSolve.

## Scope

The agent currently supports two tasks

- A manufactured Poisson problem on the unit square with a known exact solution.
- Steady Stokes flow around a cylinder, based on the NGSolve tutorial.

The model selects parameters or invokes a constrained interface. The numerical
solvers and evaluation criteria are implemented independently. Standalone
elasticity and Maxwell examples are available in `reference_solvers/`.

## Approaches

| ID | Approach |
| --- | --- |
| B1 | Regular-expression baseline without a language model |
| D1 | Model-directed selection of typed tools |
| D3 | Constrained driver generation with validation and reconstruction |
| D4 | Fixed LangGraph workflow with model-based interpretation |

D3 generates a short call to a trusted API. It does not generate a complete FEM solver.

## Getting started

Install Python 3.12 and uv, then run

```powershell
uv sync --frozen
uv run pytest -q
uv run ruff check src tests examples
```

Run the deterministic Poisson baseline and the Stokes example

```powershell
uv run python -m ngsolve_agent --output-dir results/demo
uv run python examples/stokes_cylinder.py --output-dir results/demo/stokes
```

For a model-backed run, start Ollama with a supported model installed and configure
the environment

```powershell
$env:NGSOLVE_LLM_PROVIDER = "ollama"
$env:NGSOLVE_LLM_MODEL = "qwen3.5:4b"
uv run python -m ngsolve_agent.agent_cli --architecture d4 --request "Solve the manufactured Poisson problem on the unit square with mesh size 0.1 and quadratic elements."
```

An OpenAI-compatible endpoint can also be configured using
`NGSOLVE_LLM_PROVIDER`, `NGSOLVE_LLM_BASE_URL`, `NGSOLVE_LLM_MODEL` and
`NGSOLVE_LLM_API_KEY`. Keep credentials in the environment.

## Evaluation

The benchmark compares requested settings with the executed task and checks numerical
results. For Poisson, the evaluator measures error against the exact solution.
For Stokes, it checks flux balance and the free-degree-of-freedom residual.
Divergence is recorded as a diagnostic.

Run a prompt suite with

```powershell
uv run python examples/evaluate_hard_cases.py --architectures b1 d1 d3 d4
uv run python examples/evaluate_hard_cases.py --architectures b1 d1 d3 d4 --cases data/hard_cases_v2.json
```

Model-backed suites can take considerable time. Saved outcomes are in
`docs/evidence/`. The stricter refusal policy accepts only `unsupported_request`
and `out_of_range` as explicit refusals. Invalid or incomplete runs count as failures.

### Preliminary results

Offline rescoring of the saved runs with the strict policy gives

| Suite | B1 | D1 | D3 | D4 |
| --- | --- | --- | --- | --- |
| v1, 29 scored | 15/29 | 23/29 | 19/29 | 26/29 |
| v2, 10 scored | 0/10 | 5/10 | 0/10 | 8/10 |

These results use one model and small prompt sets. Some refusals come from
deterministic filters. The scores do not establish general superiority.

Reproduce the offline scoring

```powershell
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v1_after_patch1.json --cases data/hard_cases.json
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v2.json --cases data/hard_cases_v2.json
```

Historical non-English request text has been omitted from the public evidence.
The current language-gate fixture uses a Spanish example. The original saved scores
and outcomes remain useful for auditing the scoring policy.

## Related work

- [FEABench](https://arxiv.org/abs/2504.06260) studies LLM interaction with COMSOL.
- [ALL-FEM](https://arxiv.org/abs/2603.21011) explores specialized models for FEM code.
- [PDEAgent-Bench](https://arxiv.org/abs/2605.09636) evaluates generated PDE solvers.
- [Constrained FEniCS interface](https://arxiv.org/abs/2606.10928) uses structured
  specifications and deterministic simulation templates.

## Project layout

- `src/ngsolve_agent/` contains the solvers, adapters and evaluation logic.
- `data/` contains benchmark prompts.
- `examples/` contains command-line runners and analysis tools.
- `docs/evidence/` contains saved benchmark outcomes.
- `tests/` contains offline tests.
