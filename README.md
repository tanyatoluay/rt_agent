# rt_agent: LLM-guided objective weight tuning for lung IMRT

Research code for *An LLM-Based Agentic Framework for Autonomous Objective Weight
Tuning in Radiotherapy Treatment Planning*.

In inverse planning, a treatment plan comes from minimizing a weighted sum of
objectives (PTV coverage, cord sparing, lung sparing, …). Choosing those weights
is the manual, trial-and-error part of a planner's job. This project gives a
Claude agent the same small set of tools a planner uses (inspect the plan, change
a weight, re-optimize, compare) and asks whether it tunes weights better than
simple baselines **under the same fixed optimizer budget**.

---

## 1. Overall architecture

![MCP-based agentic AI for radiotherapy planning](docs/figures/mcp_agentic_ai_architecture.svg)

Claude (in the Claude desktop app) is the agent: it observes the plan, reasons
about it and decides which objective weights to change. It reaches the planning
environment only through the **MCP server** (`rt-planner`), which exposes the
tools. PortPy computes the dose and a fixed scorecard grades the plan. The
benchmarks (fixed weights, rule-based, random search; `baselines.py`) are not AI:
they call the same tools under the same budget so Claude can be compared with them
fairly.

The MCP server exposes the **six core planning tools** (`get_objective_weights`,
`get_plan_metrics`, `evaluate_plan`, `adjust_weight`, `run_optimizer`,
`compare_iterations`) plus **two session-management helpers**
(`get_session_summary`, `reset_session`). The helpers only report or restart a
session; they are not planning actions and are not available to the scripted
agent or the baselines.

![Agentic radiotherapy planning loop](docs/figures/agentic_planning_flowchart.svg)

Everything that must be identical across methods (starting weights, admissible
actions, budget, solver, evaluation) lives in `PlanningEnvironment`. The MCP server
makes no decisions itself; it only exposes the tools to Claude.

*Option, not used for the results here:* `agent.py` drives Claude through the
Anthropic API instead of MCP (a scripted loop with a fixed model and prompt). It needs `ANTHROPIC_API_KEY`.

## 2. Pipeline

### Step by step

1. **Data.** `PortPyBackend` loads a patient from the
   [PortPy dataset](https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset)
   (downloaded automatically into `data/`). The patient folder holds:

   | File | Contents |
   |---|---|
   | `CT_Data.h5`, `CT_MetaData.json` | Planning CT |
   | `StructureSet_Data.h5`, `StructureSet_MetaData.json` | Contours (PTV, CORD, ESOPHAGUS, HEART, LUNGs, …) |
   | `OptimizationVoxels_Data.h5`, `…_MetaData.json` | CT → dose-voxel map and dose grid |
   | `PlannerBeams.json` | Beams used (7 coplanar 6 MV fields for Lung_Patient_3) |
   | `Beams/Beam_<id>_Data.h5`, `…_MetaData.json` | Beam geometry, beamlets and the **precomputed dose influence matrix** |

   There is no dose engine in this repo. Dose is always `d = A · x`, where `A`
   (dose voxels × beamlets) is read from the dataset and `x` is the beamlet
   intensities the optimizer solves for.

2. **Optimization problem.** The `Lung_2Gy_30Fx` protocol (60 Gy in 30 fractions)
   defines 15 objectives (PTV over/underdose, cord, esophagus, heart, lungs, rind
   rings, smoothness) and hard constraints. The convex problem is built with
   PortPy and solved with CVXPY (SCS by default; MOSEK or CLARABEL are optional).

3. **Action space.** A method can multiply any tunable objective weight by
   0.5, 0.75, 1.5 or 2.0, with at most 3 changes per re-optimization. Weights stay
   within [w₀/100, 100·w₀]. The smoothness term and all constraints are fixed.

4. **Budget.** 10 `run_optimizer` calls. Iteration 0 (default weights) is free.

5. **Evaluation.** An independent, frozen scorecard
   ([`config/scorecard_lung.json`](config/scorecard_lung.json)) scores every plan.
   Each criterion gets 1.0 at its goal, 0.5 at its clinical limit, and 0 at
   twice the distance from goal to limit. The plan score is a priority-weighted mean
   × 100.

   | Criterion | Goal | Limit | Priority |
   |---|---|---|---|
   | PTV D95 | ≥ 60 Gy | ≥ 57 Gy | 3 |
   | PTV Dmax | ≤ 66 Gy | ≤ 69 Gy | 2 |
   | Cord Dmax | ≤ 45 Gy | ≤ 50 Gy | 3 |
   | Esophagus Dmean | ≤ 25 Gy | ≤ 34 Gy | 1 |
   | Heart Dmean | ≤ 15 Gy | ≤ 26 Gy | 1 |
   | Lungs V20 | ≤ 25 % | ≤ 37 % | 2 |
   | Lungs Dmean | ≤ 13 Gy | ≤ 20 Gy | 2 |

6. **Methods compared.**

   | Method | Description |
   |---|---|
   | `fixed` | Default-weight plan (iteration 0) |
   | `rule` | Deterministic: worst-scoring criterion → raise the matching objective's weight |
   | `random` | Random admissible adjustments (1–3 per call) |
   | `llm` | Claude as the agent (through MCP in this study), with its full history of plans and `compare_iterations` |

7. **Logging and analysis.** Every tool call goes to `events.jsonl`, every plan to
   `iterations.jsonl`, and every LLM message to `transcript.json`. `analyze.py`
   produces summary tables, paired tests and convergence plots. `plot_dvh.py`
   draws DVHs of each method's best plan.

## 3. Results: 5 lung patients

Cohort: `Lung_Patient_6`, `7`, `23`, `28` and `32` from the PortPy dataset
(60 Gy / 30 fx, 7 planner beams each), same protocol, scorecard, solver (SCS) and
down-sampled grid as in the pipeline above. Every method has a budget of 10
optimizer calls and at most 3 weight changes per call. Raw runs are in
[`results/portpy_5pt/`](results/portpy_5pt); tables and figures in
[`results/portpy_5pt_analysis/`](results/portpy_5pt_analysis).

**How the LLM agent was run.** These LLM runs did not use the API agent loop
(`agent.py`). Instead a Claude session (Claude desktop app) acted as the agent,
with access to the six core planning tools that `mcp_server.py` exposes, under
the same budget and rules. Across the five patients it actually used four of them:

| Planning tool | Calls (5 patients) |
|---|---|
| `adjust_weight` | 43 |
| `evaluate_plan` | 31 |
| `run_optimizer` | 26 |
| `get_objective_weights` | 1 |
| `get_plan_metrics` | 0 |
| `compare_iterations` | 0 |

The runs are stored as method `llm_mcp` in
`results/portpy_5pt/` and relabelled `llm` in the analysis folder so that
`analyze.py` picks them up. One run per patient.

### Scores (mean ± SD over patients and repeats)

| Method | Best score | Criteria passed | Optimizer calls | Solver time | Total wall time |
|---|---|---|---|---|---|
| Fixed weights | 99.34 ± 0.33 | 7 / 7 | 0 | – | – |
| Rule-based | **99.99 ± 0.01** | 7 / 7 | 7 | 90 ± 31 s | 91 ± 31 s |
| Random search (5 repeats) | 99.51 ± 0.28 | 7 / 7 | 10 | 151 ± 48 s | 152 ± 49 s |
| LLM agent (via MCP, 1 run) | 99.98 ± 0.02 | 7 / 7 | 5.2 | 97 ± 53 s | 316 ± 28 s |

The agent needed fewer optimizer calls but took longer overall. Its total wall
time also counts loading the patient into the MCP session and the time between
tool calls while the agent reasons, which the scripted baselines do not have.

### Per patient

| Patient | Fixed | Rule-based | Random (mean ± SD, n = 5) | LLM agent | LLM calls used |
|---|---|---|---|---|---|
| 6 | 99.63 | 100.00 | 99.72 ± 0.12 | 99.99 | 5 |
| 7 | 99.45 | 99.99 | 99.62 ± 0.17 | 99.98 | 5 |
| 23 | 99.34 | 99.99 | 99.56 ± 0.09 | 99.98 | 5 |
| 28 | 98.78 | 99.98 | 99.05 ± 0.24 | 99.94 | 5 |
| 32 | 99.51 | 99.99 | 99.61 ± 0.11 | 99.99 | 6 |

![Best score per patient and method](results/portpy_5pt_analysis/fig_best_score_by_patient.png)

### Paired comparisons (best score, paired by patient)

| LLM agent vs | Mean difference | Wins / ties / losses | Wilcoxon p |
|---|---|---|---|
| Fixed weights | +0.64 | 5 / 0 / 0 | 0.0625 |
| Random search | +0.47 | 5 / 0 / 0 | 0.0625 |
| Rule-based | −0.01 | 0 / 0 / 5 | 0.0625 |

With 5 patients the smallest attainable two-sided p is 0.0625, so these
p-values are descriptive only.

### Dose metrics of the best plans (what the score hides)

The 0–100 score saturates near the top, so the raw dose metrics show the real
differences more clearly. Values are means over the 5 patients (random search
first averaged over its 5 repeats per patient); in brackets the mean paired
difference from the fixed-weight plan of the same patient.

| Metric | Fixed weights | Rule-based | Random search | LLM agent | Limit |
|---|---|---|---|---|---|
| PTV D95 [Gy] | 59.81 | 60.00 (+0.18) | 59.86 (+0.05) | 59.99 (+0.18) | ≥ 57 |
| PTV D98 [Gy] | 59.75 | 60.00 (+0.25) | 59.80 (+0.06) | 59.99 (+0.24) | – |
| PTV D2 [Gy] | 62.10 | 62.31 (+0.21) | 62.35 (+0.25) | 62.52 (+0.42) | – |
| PTV Dmax [Gy] | 63.36 | 63.55 (+0.19) | 63.71 (+0.35) | 63.92 (+0.57) | ≤ 69 |
| PTV homogeneity index, (D2 − D98) / Dmean | 0.039 | 0.038 (−0.001) | 0.042 (+0.003) | 0.042 (+0.003) | – |
| Cord Dmax [Gy] | 23.73 | 24.09 (+0.37) | 24.25 (+0.52) | 24.00 (+0.27) | ≤ 50 |
| Esophagus Dmean [Gy] | 3.86 | 3.94 (+0.08) | 3.80 (−0.05) | 3.89 (+0.04) | ≤ 34 |
| Heart Dmean [Gy] | 2.54 | 2.62 (+0.08) | 2.56 (+0.03) | 2.61 (+0.07) | ≤ 26 |
| Lungs V20 [%] | 9.95 | 10.00 (+0.05) | 9.95 (+0.00) | 10.04 (+0.09) | ≤ 37 |
| Lungs Dmean [Gy] | 5.50 | 5.53 (+0.03) | 5.50 (+0.00) | 5.54 (+0.04) | ≤ 20 |

**What this shows.** The rule-based tuner and the LLM agent raise target
coverage by the same amount (D95 and D98 about +0.2 Gy, reaching the 60 Gy
prescription). The rule-based tuner does it while keeping the target slightly
more homogeneous (homogeneity index 0.038 vs 0.042). The LLM agent accepts a
somewhat hotter target (D2 +0.42 Gy, Dmax +0.57 Gy) but spares the cord a little
better (+0.27 vs +0.37 Gy). Random search barely improves coverage and gives
the largest increase in cord dose. All OAR changes are a few tenths of a Gy at most, far
below every limit. The homogeneity index uses Dmean in place of D50, because D50
was not logged.

### Convergence within the budget

![Convergence, 5 patients](results/portpy_5pt_analysis/fig_convergence.png)

### DVHs of the best plan per method (Lung_Patient_28, the patient with the most headroom)

![DVH Lung_Patient_28](results/portpy_5pt_analysis/fig_dvh_Lung_Patient_28.png)

The rule-based and LLM plans (whose curves overlap) give the PTV a slightly
steeper shoulder at 60 Gy. They pay for it with somewhat more esophagus dose in
the 10–15 Gy range, though the mean stays far below the goal. Cord, heart and
lung curves are practically identical across methods.

### Interpretation

- **The LLM agent and the rule-based tuner reach the same place.** Both push
  PTV D95 from about 59.8 Gy to 60.0 Gy, mainly by raising the PTV underdose
  weight, and end within 0.01 points of each other. The LLM agent used fewer
  optimizer calls (5.2 vs 7) and stopped on its own once the score was within
  about 0.01 of the ceiling.
- **Both clearly beat fixed weights and random search** on every patient.
  Random search spends its full budget and improves less (+0.17 on average).
- **OAR sparing is essentially unchanged.** Gains in coverage cost at most a few
  tenths of a Gy in cord, esophagus and heart dose, and lung V20/Dmean move by
  less than 0.1. All plans stay far below every OAR limit.
- **Ceiling effect.** Every default plan already passes all 7 criteria
  (98.8–99.6 / 100), and the only criterion below its goal is PTV D95. With at
  most about 1 point of headroom, the scorecard cannot really separate rule-based
  and LLM tuning. Tighter OAR goals, deliberately degraded starting plans or
  harder cases are needed before the comparison is informative.

### What the agentic AI optimizes

The dose in every voxel is linear in the beamlet intensities, $d = A x$, where
$A$ is the precomputed influence matrix and $x \ge 0$ are the beamlet
intensities. For a given set of weights $w$, PortPy solves the convex problem

$$
x^*(w) = \arg\min_{x \ge 0} \; \sum_{k} w_k \, f_k(Ax) \; + \; w_s \, S(x)
\quad \text{s.t. hard dose constraints,}
$$

with one term per objective of the `Lung_2Gy_30Fx` protocol
($D_p$ = prescription dose per fraction, 60 Gy / 30 = 2 Gy; $|\cdot|$ = number of optimization voxels in a structure):

| Objective | Formula $f_k(d)$ | Default weight $w_k^0$ |
|---|---|---|
| PTV underdose | $\frac{1}{\lvert PTV \rvert}\sum_{i \in PTV} \max(D_p - d_i,\,0)^2$ | $10^5$ |
| PTV overdose | $\frac{1}{\lvert PTV \rvert}\sum_{i \in PTV} \max(d_i - D_p,\,0)^2$ | $10^4$ |
| OAR sparing, $s \in$ {CORD, ESOPHAGUS, HEART, LUNG_L, LUNG_R, LUNGS_NOT_GTV} | $\frac{1}{\lvert s \rvert}\sum_{i \in s} d_i^2$ | 10, 20, 20, 10, 10, 10 |
| Dose fall-off rings RIND_0 … RIND_4 (0–5, 5–10, 10–30, 30–50, > 50 mm around the PTV) | $\frac{1}{\lvert r \rvert}\sum_{i \in r} d_i^2$ | 5, 5, 3, 3, 3 |
| Smoothness (fixed, not tunable) | $S(x) = \frac{0.6}{n_c}\lVert Q_x x \rVert^2 + \frac{0.4}{n_r}\lVert Q_y x \rVert^2$ | 100 |

The hard constraints (max dose in the rings: 1.1, 1.05, 0.9, 0.85 and 0.75 × prescription,
plus PortPy's clinical criteria) are never changed. The protocol also lists a
linear cord overdose term (weight 100, threshold 50 Gy), but PortPy 1.2.0 does not
implement that objective type, so changing its weight has no effect.

**The agent's decision.** At each step the agent chooses up to three weights and a
factor for each:

$$
w_k \leftarrow \operatorname{clip}\!\left(\alpha_k \, w_k,\; \tfrac{w_k^0}{100},\; 100\,w_k^0\right),
\qquad \alpha_k \in \{0.5,\ 0.75,\ 1.5,\ 2.0\},
$$

then calls `run_optimizer` to get $x^*(w)$. This is repeated at most 10 times
(the optimizer budget $B = 10$).

**What it is judged on.** Each new plan is graded by the frozen scorecard. Every
criterion $c$ (PTV D95, PTV Dmax, cord Dmax, esophagus Dmean, heart Dmean, lung V20,
lung Dmean) gets a piecewise-linear score $s_c \in [0, 1]$: 1 at or better than the
goal, 0.5 exactly at the limit, and falling linearly in between and beyond. The plan score is

$$
\text{Score}(w) = 100 \cdot \frac{\sum_c p_c \, s_c\big(A\,x^*(w)\big)}{\sum_c p_c},
$$

with priorities $p_c$ (3 for PTV D95 and cord Dmax, 2 for PTV Dmax and the lung
metrics, 1 for esophagus and heart). The agent's goal is
$\max_{t \le B} \text{Score}(w^{(t)})$.

**What the agent actually changed.** On all 5 patients the only criterion below its
goal was PTV D95. The agent repeatedly doubled the **PTV underdose** weight
($10^5 \to$ up to $4.8 \times 10^6$). Early on it also halved the **RIND_0** and
**LUNGS_NOT_GTV** weights, and it lowered the **PTV overdose** weight by × 0.75 to
give coverage more room. On patient 28, where PTV Dmax approached its goal, it
raised the overdose weight again (× 1.5).

## 4. Pilot patient: Lung_Patient_3

A real lung patient from the PortPy dataset: 60 Gy / 30 fx, 7 beams,
SCS solver, about 16 s per solve on the down-sampled grid (18k × 2.5k influence matrix).
Results are in [`results/portpy_v1/`](results/portpy_v1).

### Scores

| Method | Best score | Criteria passed | Optimizer calls | Solver time |
|---|---|---|---|---|
| Fixed weights | 99.49 | 7 / 7 | 0 | – |
| Rule-based | **99.99** | 7 / 7 | 7 | 108 s |
| Random search (5 repeats) | 99.66 ± 0.13 | 7 / 7 | 10 | 149 ± 9 s |

### Dose metrics of each method's best plan

| Metric | Fixed | Rule-based | Random (rep 0) | Limit |
|---|---|---|---|---|
| PTV D95 [Gy] | 59.86 | 60.00 | 59.94 | ≥ 57 |
| PTV Dmax [Gy] | 63.28 | 63.58 | 62.83 | ≤ 69 |
| Cord Dmax [Gy] | 28.00 | 28.44 | 30.92 | ≤ 50 |
| Esophagus Dmean [Gy] | 4.35 | 4.44 | 4.99 | ≤ 34 |
| Heart Dmean [Gy] | 0.00 | 0.00 | 0.00 | ≤ 26 |
| Lungs V20 [%] | 11.55 | 11.57 | 11.61 | ≤ 37 |
| Lungs Dmean [Gy] | 5.94 | 5.96 | 6.00 | ≤ 20 |

### Convergence within the budget

![Convergence](results/portpy_v1/fig_convergence.png)

### DVHs of the best plan per method

![DVH Lung_Patient_3](results/portpy_v1/fig_dvh_Lung_Patient_3.png)

### Interpretation

- **The default plan is already clinically acceptable.** It passes all 7
  criteria and scores 99.5 / 100. The only criterion below its goal is PTV D95
  (59.86 vs 60 Gy).
- **Rule-based tuning closes that gap.** It raised the PTV underdose weight
  stepwise (10⁵ → 10⁷), bringing D95 to 60.0 Gy. The cost was a small increase
  in cord and esophagus dose, which the scorecard doesn't penalize because both
  are far below their goals. It stopped after 7 calls when no criterion was
  left to fix.
- **Random search** improves less and inconsistently (99.49–99.78). It often
  trades away OAR sparing (for example, cord Dmax rises to 30.9 Gy).
- **The DVH curves almost overlap.** On this patient, all methods produce
  practically equivalent plans.
- **Ceiling effect.** With about 0.5 points of headroom, this scorecard can't
  separate the methods on this patient. Before the LLM experiments, the scorecard
  goals should be tightened (OAR goals closer to what is achievable), or the
  search should start from a deliberately degraded plan, or the cohort should
  include harder cases.
- **Heart.** The heart gets 0 Gy on this patient, so `HEART_Dmean` passes
  trivially and its DVH panel is empty. It is most likely outside the treated region.

## 5. Repository layout

```
rt_agent/
├── rt_agent/
│   ├── environment.py        # budget, validation, solve cache, the six tools
│   ├── scorecard.py          # piecewise-linear plan-quality score
│   ├── agent.py              # Claude API agent loop (optional)
│   ├── baselines.py          # fixed, rule-based, random search
│   ├── mcp_server.py         # same tools exposed to the Claude desktop app
│   ├── logger.py, config.py, tools.py
│   └── backends/
│       ├── base.py           # PlanningBackend interface + DVH helper
│       ├── portpy_backend.py # the only file that touches PortPy
│       └── toy_backend.py    # 2D phantom with a synthetic influence matrix
├── config/
│   ├── experiment.json       # toy experiment
│   ├── portpy_lung.json      # real PortPy experiment
│   ├── scorecard_lung.json   # frozen evaluation criteria
│   └── claude_desktop_config.example.json
├── scripts/
│   ├── validate_environment.py
│   ├── run_experiment.py
│   ├── analyze.py
│   └── plot_dvh.py
├── tests/mock_client.py      # fake Claude client for offline tests
└── results/                  # experiment outputs (portpy_v1 = example above)
```

## 6. Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Toy backend** (no PortPy, no API key, runs in seconds):

```bash
python scripts/validate_environment.py
python scripts/run_experiment.py --methods fixed,rule,random
python scripts/run_experiment.py --mock --out results/mock_test   # tests the LLM loop offline
```

**PortPy (real patients).** `config/portpy_lung.json` lists the five cohort
patients (`Lung_Patient_6`, `7`, `23`, `28`, `32`; about 0.3–1.8 GB each with the
planner beams). Each one is downloaded from Hugging Face on first use:

```bash
python scripts/validate_environment.py --config config/portpy_lung.json
python scripts/run_experiment.py --config config/portpy_lung.json --methods fixed,rule,random --out results/portpy_5pt
python scripts/analyze.py results/portpy_5pt
python scripts/plot_dvh.py results/portpy_5pt --patient Lung_Patient_28
```

To reproduce the pilot (section 4), add `--patients Lung_Patient_3 --out results/portpy_v1`.

**LLM methods.** These need an Anthropic API key, billed separately from a Claude.ai subscription:

```bash
export ANTHROPIC_API_KEY=...
python scripts/run_experiment.py --config config/portpy_lung.json --methods llm --out results/portpy_5pt
```

Finished runs are skipped on re-run, so you can add the LLM methods to an
existing results folder. Add `--no-cache` for final timing runs.

**Solver.** SCS is the default (free, about 6–16 s per solve here). MOSEK is
faster but needs a free academic license. CLARABEL also works.

**Claude desktop app demo.** Add the block in
`config/claude_desktop_config.example.json` (with your absolute paths) to the
app's MCP config. The `rt-planner` tools then appear in chat. The server loads one
patient per session: set `RT_AGENT_CONFIG` to `config/portpy_lung.json` and
`RT_AGENT_PATIENT` to the patient id (default: the first patient in the config).
Logs go to `results/mcp_sessions/<timestamp>/` (or `RT_AGENT_LOG_DIR`).

## 7. Reproducibility notes

- **Config and scorecard** are saved with every experiment (`config_used.json`),
  whichever way the agent is run.
- **Scripted API agent (`agent.py`, method `llm`).** The model
  id, temperature and max tokens come from the `llm` block of the config, the
  system prompt is fixed in code (`agent.SYSTEM_PROMPT`), and the full
  conversation (every message and tool call) is saved as `transcript.json` per
  run. These runs are fully reproducible from the repository.
- **Claude desktop sessions through MCP (the results in section 3, method
  `llm_mcp`).** The model is whatever the desktop app uses at the time, not
  `llm.model` from the config; the instructions come from the app plus the MCP
  server's tool descriptions, not `agent.SYSTEM_PROMPT`; and no `transcript.json`
  is written. The environment still logs every tool call (`events.jsonl`) and
  every plan (`iterations.jsonl`), so the weight trajectory is fully
  reproducible, but the agent's reasoning is not. Record the model name and date
  when reporting such runs.
- Invalid tool calls are rejected without changing state, and they are counted
  as a measure of decision consistency.
- With fewer than 6 patients, the Wilcoxon signed-rank test can't reach
  p < 0.05. In that case `analyze.py` reports per-patient wins and effect sizes.
- PortPy 1.2.0 needed two compatibility workarounds (see `portpy_backend.py`).
  Influence-matrix down-sampling is applied after construction.

## Acknowledgements

Planning data and optimization tools:
[PortPy](https://github.com/PortPy-Project/PortPy) (Memorial Sloan Kettering).
