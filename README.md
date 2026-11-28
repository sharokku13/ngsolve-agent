# NGSolve Agent - status, related work and positioning

Draft for the meeting in the week of 16 November 2026.

## 1. What exists today

- Two supported tasks: a manufactured Poisson problem on the unit square, and the NGSolve
  tutorial Stokes flow around a cylinder. Both have a deterministic solver and an independent
  evaluator with thresholds fixed in code.
- Three LLM architectures on the same tasks and the same local model (Ollama, qwen3.5:4b):
  D1 (the model chooses typed tools), D4 (a fixed LangGraph workflow), D3 (the model writes a
  two-line driver, an AST check rebuilds it, a child process runs it).
- Evidence so far is thin. D1/D3/D4 each succeeded once on Poisson P4 and Stokes S1; D1 and D4
  repeated P4 three times. All of this was produced before the evaluator thresholds were taken
  away from the model, so it must be re-run before it is quoted.
- Known weaknesses: the model temperature is 0, so repeats are not independent samples; the
  request-scope check is a keyword filter, so the LLM only fills in one to four numbers; there
  are no refusal, ambiguous or adversarial test prompts yet; D3 does not yet generate new FEM
  code.

## 2. Related work (checked against the source pages)

| Work | Facts checked |
|---|---|
| FEABench | arXiv 2504.06260 (Apr 2025), first author N. Mudur, NeurIPS 2024 workshops. COMSOL via its API; best strategy produced executable API calls 88% of the time, and no tested system solved a problem fully and correctly. |
| ALL-FEM | arXiv 2603.21011; Comput. Methods Appl. Mech. Eng. 457:118985 (2026). FEniCS; 1004 scripts; fine-tuned 3B–120B models; 39 benchmarks; best code-level success 71.79% (GPT OSS 120B, multi-agent). |
| PDEAgent-Bench | arXiv 2605.09636 (10 May 2026). 645 instances, 6 categories, 11 PDE families; DOLFINx, Firedrake, deal.II tracks (no NGSolve). Staged scoring: executable, accurate, efficient. |
| ModSolAgent | IEEE Trans. Industrial Informatics 22(6):4693–4704 (2026), DOI 10.1109/TII.2026.3669495. Abaqus scripts; 83.3% success; AbqInstruct dataset for small models. |

Related work that was not in the first blueprint:

- **OASiS / openPASO** (Hereon-InstituteMS, Zenodo 10.5281/zenodo.20543501): an MCP server that
  connects coding agents to several finite element codes, NGSolve among them, with a pitfall
  knowledge base and a critic sub-agent. Its release notes report pass rates from 204 benchmark
  cells. These numbers are self-reported and I did not read the underlying paper.
- **Upadhyay & Reinhart**, arXiv 2606.10928: the LLM only parses text into a JSON specification;
  deterministic FEniCS templates do the numerics. Closest in spirit to D3/D4 here. Their parser
  benchmark (accept / ambiguous / invalid prompts, five repeats at temperature 0) is a good model
  for the missing tests.
- **CAX-Agent**, arXiv 2605.15218: a controlled comparison of error-recovery settings for APDL.

Not yet read in full: FEM-Bench (arXiv 2512.20732), MCP-SIM, PDE-Agent, AutoPDE, the survey
"Large language models for partial differential equation workflows" (arXiv 2608.03600).

## 3. Positioning

"An LLM drives FEM software" is not new, and an NGSolve MCP server already exists. A defensible
and narrower claim: a controlled comparison of typed tools, a fixed workflow and constrained
driver generation on NGSolve, scored by one trusted evaluator that the model cannot influence,
with refusal and ambiguous cases and with all runs published. This is a hypothesis to test, not
a claim of being first.

## 4. NGSolve pitfalls that can become tests

From the supplied documentation review (the NGSolve tutorials are the sources; I did not re-check
each page):

- A Dirichlet regex that matches no boundary name leaves a singular system.
- Solving without `fes.FreeDofs()` ignores the constraints.
- Inhomogeneous Dirichlet data needs the lifting step (`r = f.vec - a.mat * gfu.vec`).
- P2-P1 with discontinuous pressure is unstable for Stokes; Taylor-Hood is the documented pair.
- Maxwell needs `HCurl`, not `VectorH1`.
- Curved geometry needs `mesh.Curve(3)`.
- Overwriting the coordinate variables `x`, `y`, `z` silently changes integrals.
- Pure-Neumann Poisson is singular.

These make a natural fault-injection list for the benchmark.

## 5. SuiteSparse (Dziekonski group)

The group has exactly five matrices: `gsm_106857`, `dielFilterV2clx`, `dielFilterV2real`,
`dielFilterV3clx`, `dielFilterV3real`. They come from high-order vector finite elements for
microwave filters; the dielFilter meshes were made with Netgen. Sizes are 0.42–1.16 million
unknowns. They are matrices only (no mesh, spaces or weak form), so they suit a solver or
preconditioner study, not an agent benchmark. Suggested as a separate track.
2. Is a constrained driver (D3 as now) enough for the demo, or should it become real code
   generation with retrieval over the NGSolve documentation?
3. Which repository is the main one, and who should get access?
