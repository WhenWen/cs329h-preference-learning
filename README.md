# Where Does Preference Learning Converge?
Numerical experiments for the Stanford CS329H report by Rui Sun and Kaiyue Wen. We compare DPO, IPO, and RLHF when the comparison pool changes with the learned policy. The code measures fixed-point bias, local stability, and convergence with a running average of past policies.

The [Lean formalization](lean/README.md) includes build instructions and theorem coverage.

## Reproduce results locally

Use Python 3.11 or newer. From the repository root, run:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy matplotlib pandas
export LOOP_RUN_DIR="$(mktemp -d)"
python sim/block4/check.py
python tools/plot.py
```

The first command after the environment setup checks the population update maps, their analytic derivatives, and finite-step multipliers for DPO and IPO. It writes the numerical error to the temporary run directory. The plotting script writes eight PDFs to `figures/`, including the reward-speed window, small-perturbation agreement, held-out human-vote results, and the judge sensitivity comparison. The plotted input tables are included in `data/tables/`. The script uses those recorded measurements; it does not rerun the experiments that produced them.

## Find an experiment

| Report question | Source directories | What to look for |
| --- | --- | --- |
| Which policies are fixed points? | `sim/block5/`, `sim/bias_crossover/` | Rankings, fixed-point computations, and mixed-pool bias |
| When do small perturbations decay? | `sim/n01/`, `sim/n02/`, `sim/block3/`, `sim/block4/` | Balanced cycles, asymmetric cycles and mixtures, random tournaments, and damped policy updates |
| What happens under averaging? | `sim/block07/`, `sim/n07b/`, `sim/t5/` | Continuous flow, discrete schedules, and convergence diagnostics |
| Do perturbations produce sustained oscillations? | `sim/n13/`, `sim/n13b/`, `sim/n23/` | Critical speeds, small starts, and trajectory classification |
| Does the tabular prediction transfer to neural updates? | `sim/block08/`, `sim/n08d/`, `sim/n24/` | Population and finite-batch trajectories; the two plotted traces use runs r1046 and r1048 |
| What do measured preferences show? | `sim/n20/`, `sim/n21/`, `sim/n27/`, `sim/n28/` | Tie-aware null tests, held-out vote prediction, judge cycles, and updates on empirical matrices |
| How were results pooled and checked? | `sim/assembly/`, `sim/n102/`, `sim/n103/` | Analysis snapshots, inference sensitivity, and independent stability-edge checks |

## Experimental settings and provenance

The original simulation names are retained so that paths in published run records still identify the source. [Source revisions](provenance/source-revisions.json) gives the campaign run and original Git commit used to export each component. [File hashes](provenance/source-sha256.json) identify the exact exported source files. The campaign used multiple branches. Each directory therefore records its own revision.

In the original balanced-grid scripts, `lam` denotes the current-policy share; the report uses the offline share, so epsilon equals one minus lambda. The balanced RLHF grid uses a BT logit coefficient equal to four times the report's regularization strength in win-rate units. See the individual scripts for the parameterization of other experiment families.

For a complete run, consult the corresponding module's command-line arguments and its shell wrapper. The campaign wrappers record the original execution environment. Some analyses read earlier run artifacts from the authors' cloud storage, and judge or neural runs need additional model dependencies. Obtain original human-vote and judge datasets from their providers under the applicable terms. The repository ships code, selected configuration files, and aggregate measurements. The large campaign archive, cloud storage access, raw votes, and model weights are separate prerequisites for the corresponding full sweeps.
