# FEA Surrogate Model — Linear-Elastic Compression

A neural-network **surrogate** for 3-D linear-elastic compression of a rectangular block.
It learns the input→output map of a CalculiX finite-element solver, so that predictions
that take **seconds in FEA** return in **microseconds** — with a live Streamlit demo.

> Built as a portfolio project to learn FEA fundamentals, the CalculiX → PyTorch data
> pipeline, and ML-for-simulation surrogate modeling end to end.

---

## What it does

Given a parameterized rectangular block under axial compression, the model predicts:

- **Maximum displacement** (m)
- **Maximum von Mises stress** (Pa)

from **7 inputs**: block dimensions `Lx, Ly, Lz`, material `E` and `ν`, applied `load`,
and a derived `nominal_stress = load / (Lx·Ly)`.

---

## Pipeline

```
generate_nodes.py    →  writes a parametric CalculiX .inp (8×8×8 hex mesh)
Parametric_sweep.py  →  samples ~1500 random cases, runs CalculiX, aggregates results
job_status.py        →  runs ccx + validates output is physical (guards silent failures)
parse_output.py      →  parses the CalculiX .frd / .dat result files
mlp_model.py         →  trains the MLP, saves model + scalers
error_anlysis.py     →  MAPE / R² and error figures
app.py               →  Streamlit demo (sliders + material dropdown + OOD guards)
```

The aggregated dataset (`training_data/simulation_data.parquet`) and the trained model
(`models/`) are committed, so you can **run the demo without re-running any FEA**.

---

## Model

| Item | Value |
|---|---|
| Architecture | `Linear(7→64) → ReLU → Linear(64→64) → ReLU → Linear(64→2)` |
| Target transform | `log10` (spans many orders of magnitude) |
| Scaling | `StandardScaler` on inputs and (log) targets |
| Loss / optimizer | MSE / Adam, lr = 1e-3, 3000 epochs |
| Train/test split | 80 / 20, `random_state=42` |

### Results

Final MLP on the held-out 20% test set (targets `log10`-transformed):

| Metric | Max displacement | Max von Mises |
|---|---|---|
| Test MAPE | **3.08 %** | **2.86 %** |

Both outputs land under the 5% target. A separate linear-regression baseline
(`baseline.py`) shows the payoff of one physics-informed feature — adding
`nominal_stress = load / (Lx·Ly)` lifted baseline R² from `[0.665, 0.608]` to
`[0.849, 0.936]` for `[disp, vm]`.

![Prediction error before log transform](disp_vm_error.png)
![Prediction error after log transform](disp_vm_error_after_log.png)

> The `log10` target transform was the key fix: displacement spans several orders of
> magnitude across the dataset, so a raw-scale MSE loss was dominated by the largest
> cases and quietly tolerated ~8% error on the smallest ones. Training in log space
> weights all magnitudes evenly and cut displacement MAPE from ~8% to ~3%.

---

## Three failure modes

The most instructive part of this project was where it broke. Each failure became a
guard in the pipeline.

**1. The FEA solver reported success on physically invalid runs.**
A simulation with no boundary conditions has rigid-body freedom, so its stiffness matrix
**K** is singular and the static solve `K·u = F` is ill-posed. CalculiX doesn't error on
this — it returns the trivial all-zero displacement field *and a clean exit code*. Trusting
the exit code would have silently poisoned the training set with zero-everything rows. Fix:
`job_status.py` validates **output content**, not just the return code, via three checks
ordered cheapest-first — `returncode ≠ 0` (hard crash), `len(disp) == 0` (no/truncated
output), and `max_disp == 0` (singular/floating body under load).

**2. A near-perfect R² hid a real error.**
The model scored R² ≈ 0.999 while displacement MAPE was ~8%. R² is dominated by the
large-magnitude cases the model nailed, so it masked consistent error on the small ones.
Plotting per-case error vs. true displacement (instead of trusting the average) showed a
funnel shape — the raw-scale MSE loss was neglecting small targets. `log10`-transforming
both targets weighted all magnitudes evenly and dropped displacement MAPE to ~3%.

**3. Out-of-distribution inputs failed confidently and silently.**
Probing with out-of-range inputs produced two extrapolation failures: an `inf` prediction
from an input 659σ outside the training distribution (a tiny cross-section → enormous
nominal stress → `10**` overflow), and a *plausible-looking but 2×-wrong* prediction in a
sparse geometric corner (aspect ratio 8.2, with zero similar rows among 1500 training
samples). The lesson: being in-range on each feature individually is not the same as being
in-distribution jointly. The demo now guards against this with two out-of-distribution
warnings on the **derived** features, triggered past the 99th percentile of the training
data — aspect ratio ≥ 8.52 and |nominal stress| ≥ 1.97 × 10⁷ Pa.

---

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Launch the interactive demo
streamlit run app.py
```

To regenerate the dataset from scratch (requires CalculiX `ccx` on PATH):

```bash
python Parametric_sweep.py      # runs ~1500 FEA jobs → simulation_data.parquet
python mlp_model.py             # retrains → models/
```

> `Parametric_sweep.py` writes raw per-simulation CalculiX files (gitignored) and the
> aggregated `simulation_data.parquet`. The committed parquet is the output of that step.

---

## Stack

CalculiX (FEA solver) · PyTorch · scikit-learn · pandas · Streamlit

## Author

Derrick Yan — B.S. Materials Science Engineering, Ohio State University (2025)
