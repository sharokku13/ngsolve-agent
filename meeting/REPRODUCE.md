# Reproducing the meeting examples

The presentation describes the current prototype and preliminary historical experiments.
The Poisson and Stokes demonstration runs were executed locally on 19 December 2026.
The strict scores were calculated from saved outcomes without new LLM calls.

From the repository root, with `uv` installed:

```powershell
uv sync --frozen
uv run pytest -q
uv run ruff check src tests examples
uv run python -m ngsolve_agent --output-dir results/meeting_demo
uv run python examples/stokes_cylinder.py --output-dir results/meeting_demo/stokes
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v1_after_patch1.json --cases data/hard_cases.json
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v2.json --cases data/hard_cases_v2.json
```

The demonstration outputs are written under `results/`, which is ignored by Git.
For an LLM run, configure the provider as described in the root README.
