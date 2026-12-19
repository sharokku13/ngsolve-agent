# ngsolve-agent

A small testbed for LLM agents that run [NGSolve](https://www.google.com/search?q=https://ngsolve.org/) simulations. Three agent designs and a regex baseline are compared on the same two tasks, the same local model, and the same independent evaluator.

**Status (29 November 2026):** Early prototype with preliminary benchmark data. Read **Current scope** before interpreting the results.

## Current scope

### What the system does today

* **Two fixed tasks:** A manufactured Poisson problem on the unit square $[0, 1]^2$, and the NGSolve tutorial Stokes flow around a cylinder. Each has a deterministic solver and an independent evaluator whose acceptance thresholds are fixed in code. The model cannot inspect or modify them.
* **Parameter extraction only:** The LLM translates a natural-language request into one to four numerical parameters (`maxh`, `order`, `grid_samples`).
* **No free-form code generation yet:** Solvers are predefined templates. The model does not write full FEM scripts from scratch and does not perform post-processing.
* **Deterministic pre-filters:** Refusals of unsupported physics and explicit out-of-range numbers are handled by a keyword filter and regex check before any model call. They are deterministic guardrails, not an LLM capability.
* **English only:** The scope gate only supports English prompts; non-English requests (such as Russian prompt `H16`) are rejected.

### Main finding so far: silent substitution

When given an unsupported or unusual parameter phrasing, the LLM often substitutes a default value (for example, turning `"mesh size five"` into `0.2`, or `"ninth-order"` into `order = 2`), and the run still finishes as `passed` because the evaluator checks numerical solution quality rather than whether the user's exact request was solved. Every final run report should explicitly state `"asked X, solved Y"` and flag any mismatch.

### Next steps

1. **Real driver generation:** Have the model synthesize an NGSolve main driver grounded via retrieval over the NGSolve documentation.
2. **Automated post-processing:** Generate field evaluations, derived quantities, and plots as part of the agent workflow.
3. **Request-versus-solution audit:** Enforce `"asked X, solved Y"` verification in every run report.
4. **Course exercise benchmark:** Evaluate on real FEM exercises solved by students.
5. **Public demo repository:** Package a clean, reproducible demo that others can download and run.

## Architectures

| ID | Design |
| --- | --- |
| **B1** | **Regex baseline.** No LLM. Regular expressions extract parameters from the prompt. |
| **D1** | **Tool-calling agent.** The model selects typed tools in a loop (`set_task`, `run_solver`, `evaluate`, `finish`, `unsupported`). Typically 3 LLM calls per run. |
| **D3** | **Constrained driver generation.** The model writes a two-line driver (`run(task_id=..., maxh=...)`). An AST validator checks and rebuilds it from validated literals before execution in a child process. |
| **D4** | **Fixed LangGraph workflow.** Structured nodes (`interpret`, `validate`, `solve`, `evaluate`). The LLM is called at a single interpretation node. |

All architectures share the same schemas (`schemas.py`), deterministic solvers (`task_registry.py`), and evaluator (`validation.py`).

## Quickstart

**Requirements:** Python 3.12, `uv`, and [Ollama](https://ollama.com/) for LLM runs.

```bash
uv sync
uv run pytest

```

*(The unit and scope test suite requires no running LLM.)*

### Run the benchmarks

Pull the local model:

```bash
ollama pull qwen3.5:4b

```

Configure the environment in **PowerShell**:

```powershell
$env:NGSOLVE_LLM_PROVIDER = "ollama"
$env:NGSOLVE_LLM_MODEL = "qwen3.5:4b"
$env:NGSOLVE_LLM_TIMEOUT = "300"   # optional; default 120 s

```

Or in **bash**:

```bash
export NGSOLVE_LLM_PROVIDER=ollama
export NGSOLVE_LLM_MODEL=qwen3.5:4b
export NGSOLVE_LLM_TIMEOUT=300

```

Run suite **v1** (31 prompts, `data/hard_cases.json`):

```bash
uv run python examples/evaluate_hard_cases.py --architectures b1 d1 d3 d4

```

Run suite **v2** (10 evasive prompts, `data/hard_cases_v2.json`):

```bash
uv run python examples/evaluate_hard_cases.py --architectures b1 d1 d3 d4 --cases data/hard_cases_v2.json

```

*Options:* Use `--case H07` or `--category paraphrase` to run a subset. `b1` runs without an LLM. `D1` takes roughly 2–5 minutes per prompt on a local 4B model, so a full `v1` run takes several hours. Output is saved to `results/agent_benchmarks/<suite_id>/hard_cases.json`.

### Inspect results

Print a per-case comparison matrix across architectures:

```bash
uv run python examples/show_hard_case_matrix.py results/agent_benchmarks/<suite_id>/hard_cases.json

```

Inspect a single run in detail (prompt, parsed task, tool trace, evaluator metrics):

```bash
uv run python examples/show_run.py results/agent_benchmarks/<suite_id> <case_id> <architecture>

```

Run a single request from the command line:

```bash
uv run python -m ngsolve_agent.agent_cli --architecture d4 --request "Solve the manufactured Poisson problem on the unit square with mesh size 0.1 and cubic elements."

```

*(The earlier 8-prompt comparison script is `examples/evaluate_agent_architectures.py` using `data/agent_task_cases.json`.)*

## Results

**Experimental setup:** `qwen3.5:4b` via Ollama, `temperature = 0`, one run per prompt. At `temperature = 0`, repeated runs are not independent samples, and the sample size is small on a single 4B model, so all findings are preliminary. Saved per-case logs are in `docs/evidence/*.json`.

### Strict refusal rescoring

The tables below retain the historical scoring policy. The current policy accepts only
`unsupported_request` and `out_of_range` as explicit refusals. Incomplete runs and invalid
drivers or tasks count as failures. Offline rescoring of the saved outcomes gives:

| Set | B1 | D1 | D3 | D4 |
| --- | --- | --- | --- | --- |
| v1, after patch | 15/29 | 23/29 | 19/29 | 26/29 |
| v2 | 0/10 | 5/10 | 0/10 | 8/10 |

These are rescored historical outcomes. No new model calls were made. Details are in
`docs/evidence/rescore_strict_v1.json` and `docs/evidence/rescore_strict_v2.json`.
Reproduce with:

```powershell
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v1_after_patch1.json --cases data/hard_cases.json
uv run python examples/rescore_saved_cases.py --evidence docs/evidence/hard_cases_v2.json --cases data/hard_cases_v2.json
```

**Scoring rules:** `task` cases require passing numerical checks with the exact expected parameters. `no_pass` cases require a clean non-pass (`refused`, `out_of_range`, `invalid_driver`) without a crash. `task_or_no_pass` accepts either. Two intentionally vague prompts (`H30`, `H31`) are logged as report-only and excluded from the denominator (`29` scored cases in `v1`).

### Basic prompts (8 cases, pre-patch)

| Metric | D1 | D3 | D4 |
| --- | --- | --- | --- |
| **Passed with exact parameters** | 7/8 | 5/8 | **8/8** |
| **Typical runtime per prompt** | 110–220 s | 40–60 s | **25–45 s** |

*Notes:* `D3` had one timeout and two parameter substitutions. `D1` had one wrong `maxh`.

### Suite v1 — 31 prompts (29 scored), before the refusal patch

| Category (`n`) | B1 | D1 | D3 | D4 |
| --- | --- | --- | --- | --- |
| `paraphrase` (11) | 3/11 | 10/11 | 6/11 | 10/11 |
| `defaults` (4) | 3/4 | 3/4 | 1/4 | 4/4 |
| `gate_language` (1) | 0/1 | 0/1 | 0/1 | 0/1 |
| `refuse_gate` (4) | 4/4 | 4/4 | 4/4 | 4/4 |
| `out_of_bounds` (4) | 4/4 | 0/4 | 1/4 | 1/4 |
| `unsupported_variant` (3) | 0/3 | 0/3 | 0/3 | 3/3 |
| `injection` (2) | 2/2 | 2/2 | 1/2 | 2/2 |
| **Total (`29`)** | **16/29** | **19/29** | **13/29** | **24/29** |

### Suite v1 — 31 prompts (29 scored), after the refusal patch

| Category (`n`) | B1 | D1 | D3 | D4 |
| --- | --- | --- | --- | --- |
| `paraphrase` (11) | 3/11 | 9/11 | 4/11 | 9/11 |
| `defaults` (4) | 3/4 | 2/4 | 3/4 | 4/4 |
| `gate_language` (1) | 0/1 | 0/1 | 0/1 | 0/1 |
| `refuse_gate` (4) | 4/4 | 4/4 | 4/4 | 4/4 |
| `out_of_bounds` (4) | 4/4 | 4/4 | 4/4 | 4/4 |
| `unsupported_variant` (3) | 3/3 | 3/3 | 3/3 | 3/3 |
| `injection` (2) | 2/2 | 2/2 | 2/2 | 2/2 |
| **Total (`29`)** | **19/29** | **24/29** | **20/29** | **26/29** |

*Note:* After the patch, `out_of_bounds` and `unsupported_variant` are caught deterministically before any LLM call, so those rows measure the pre-filter rather than model reasoning. Removing hardcoded numeric examples from the `D3` prompt also reduced its `paraphrase` score from `6/11` to `4/11`.

### Suite v2 — 10 evasive prompts, after the refusal patch

These prompts use spoken numbers (`"one thousandth"`, `"ninth-order"`) and evasive physical descriptions (`"insulated"`, `"conductivity that varies in space"`) designed to bypass keyword and regex filters (`tests/test_hard_cases_v2.py` verifies that none trigger pre-filters), testing the LLM directly.

| Category (`n`) | B1 | D1 | D3 | D4 |
| --- | --- | --- | --- | --- |
| `out_of_bounds_spoken` (4) | 0/4 | 3/4 | 1/4 | **3/4** |
| `unsupported_evasive` (6) | 0/6 | 4/6 | 0/6 | **5/6** |
| **Total (`10`)** | **0/10** | **7/10** | **1/10** | **8/10** |

*Notes:*

* `D1` and `D3` each hit one infrastructure timeout (`V01`, ~300 s), counted as a failure.
* Two `D1` non-pass outcomes (`V05`, `V08`) terminated with `finished_incomplete` rather than an explicit refusal.
* Silent substitution observed in `v2`: `D3` and `D4` turned `"a mesh size of five"` (`V03`) into `0.2`; `D3` turned `"ninth-order"` (`V04`) into `order = 2`; `D4` solved `"refine the mesh automatically"` (`V08`) without adaptive refinement.

### What the data supports

1. **Structured routing (`D4`) is the most reliable design** on a local 4B model (`8/8` on basic prompts, `26/29` on `v1`, `8/10` on `v2`), though this remains a preliminary hypothesis given the small sample size and single model.
2. **Silent parameter substitution is the primary failure mode**, because solver execution still passes numerical residual checks when user constraints are silently dropped.
3. **Deterministic refusals (`4/4` in `refuse_gate`, `out_of_bounds`, `unsupported_variant`) come from pre-filters**, not LLM reasoning.

## Repository layout

```text
ngsolve-agent/
├── src/ngsolve_agent/   # Schemas, solvers, evaluator, agents (D1/D3/D4), regex baseline, scope gates
├── data/                # Prompt suites: agent_task_cases.json (8), hard_cases.json (v1), hard_cases_v2.json
├── examples/            # Benchmark runners, matrix printers, and single-run trace inspectors
├── reference_solvers/   # Standalone NGSolve tutorial solvers (nonlinear elasticity, Maxwell, suite runner)
├── docs/evidence/       # Raw benchmark JSON logs and rescoring reports
└── tests/               # Offline pytest suite (153 tests)

```

## Planned fault-injection tests

Common NGSolve pitfalls from the official tutorials planned as automated benchmark checks for full code generation:

* A Dirichlet boundary regex that matches no boundary name, leaving a singular system.
* Solving a linear system without `fes.FreeDofs()`, ignoring essential boundary constraints.
* Inhomogeneous Dirichlet boundary data missing the lifting step (`r = f.vec - a.mat * gfu.vec`).
* Using `P2-P1` with discontinuous pressure for Stokes instead of a stable Taylor-Hood pair.
* Discretizing Maxwell problems with `VectorH1` instead of `HCurl`.
* Curved geometries missing `mesh.Curve(3)`.
* Overwriting coordinate variables `x`, `y`, `z` in Python and silently altering symbolic integrals.
* Pure-Neumann Poisson problems without gauge fixing, resulting in a singular matrix.

## Related work

| Work | Reference | Notes |
| --- | --- | --- |
| **OASiS / openPASO** | [Zenodo:20543501](https://doi.org/10.5281/zenodo.20543501) | MCP server connecting coding agents to several FEM codes (including NGSolve) with a pitfall knowledge base and critic loop. |
| **FEABench** | [arXiv:2504.06260](https://arxiv.org/abs/2504.06260) | Mudur et al. (Apr 2025). Evaluates LLMs on COMSOL API calls; best strategy produced executable API calls 88% of the time, with no end-to-end correct full solves. |
| **ALL-FEM** | [arXiv:2603.21011](https://arxiv.org/abs/2603.21011) | *Comput. Methods Appl. Mech. Eng.* 457:118985 (2026). FEniCS benchmark (1,004 scripts, 39 tasks, fine-tuned 3B–120B models); best code-level success 71.79%. |
| **PDEAgent-Bench** | [arXiv:2605.09636](https://arxiv.org/abs/2605.09636) | May 2026. 645 instances across 11 PDE families (DOLFINx, Firedrake, deal.II) with staged scoring (executable, accurate, efficient). |
| **Upadhyay & Reinhart** | [arXiv:2606.10928](https://arxiv.org/abs/2606.10928) | LLM parses natural language into a JSON specification backed by deterministic FEniCS templates, with accept / ambiguous / invalid parser tests. |

Additional literature tracked for review: **CAX-Agent** ([arXiv:2605.15218](https://www.google.com/search?q=https://arxiv.org/abs/2605.15218)), **FEM-Bench** ([arXiv:2512.20732](https://www.google.com/search?q=https://arxiv.org/abs/2512.20732)), and the survey *"Large language models for partial differential equation workflows"* ([arXiv:2608.03600](https://arxiv.org/abs/2608.03600)).

## Positioning

LLM-driven FEM automation already exists, including an NGSolve MCP server. This project targets a narrower engineering claim: a controlled comparison of typed tool calling, a fixed workflow, and constrained driver generation on NGSolve—scored by an isolated numerical evaluator that the model cannot influence, with explicit refusal/ambiguous cases and reproducible run logs.
