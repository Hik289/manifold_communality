<div align="center">
  <h1>BinMass: Optimizing Ordered Thresholds through the Histogram of the Data</h1>
  <p>
    <a href="#-installation"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
    <a href="#-installation"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
    <a href="https://github.com/Hik289/manifold_communality/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_communality/actions/workflows/ci.yml/badge.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="#-citation"><img alt="Paper: ICML 2027 (under review)" src="https://img.shields.io/badge/Paper-ICML%202027%20(under%20review)-4B6EAF.svg"></a>
    <a href="#-reproducing-the-experiments"><img alt="Runs: 2000 epochs" src="https://img.shields.io/badge/Runs-2000%20epochs-6f42c1.svg"></a>
  </p>
  <p>Official code for <b>BinMass</b>, an optimizer for groups of ordered thresholds (spline knots, ordinal cutpoints,<br>bin edges) that moves the histogram of the data between consecutive thresholds instead of the thresholds.</p>
  <p>
    <a href="#-method"><img alt="Method" src="https://img.shields.io/badge/Method-1d8a4a?style=for-the-badge"></a>
    <a href="#-theory-at-a-glance"><img alt="Theory" src="https://img.shields.io/badge/Theory-e0861a?style=for-the-badge"></a>
    <a href="#-results"><img alt="Results" src="https://img.shields.io/badge/Results-2f6fd0?style=for-the-badge"></a>
    <a href="#-quick-start"><img alt="Quick start" src="https://img.shields.io/badge/Quick%20start-7d4cc6?style=for-the-badge"></a>
    <a href="#-reproducing-the-experiments"><img alt="Reproduce" src="https://img.shields.io/badge/Reproduce-3d4450?style=for-the-badge"></a>
    <a href="#-citation"><img alt="Citation" src="https://img.shields.io/badge/Citation-8a8f98?style=for-the-badge"></a>
  </p>
</div>

> Many models cut the line of a scalar variable with learned, ordered thresholds: the spline knots of
> Kolmogorov–Arnold networks, the cutpoints of ordinal regression, the edges of learned bins. A gradient step on the
> raw values moves each threshold by a distance on that line, so it reorders thresholds where the data are dense and
> barely moves those where the data are sparse. **BinMass** optimizes thresholds in **mass coordinates**, the centred
> log-masses of the histogram they induce on the data, and wraps any first-order optimizer. Every iterate stays
> ordered for any step size, every mass changes by a bounded factor per step, the update is the same in any units of
> the variable, and the Fisher matrix of bin membership has condition number below 2 after diagonal scaling.

<p align="center">
  <img src="assets/binmass_overview.png" width="100%" alt="Top: two ordered thresholds cut a density into three masses; the chart maps them to the mass coordinates s = clr(m), where one step is a centred shift on a plane and, under the Fisher embedding 2 sqrt(m), a curve on the sphere (schematic); the quantile function maps the new masses back to ordered thresholds. A row of condition numbers after diagonal scaling: of order K squared for raw thresholds and 1 for mass coordinates at equal masses, below 2 for any masses. Bottom: one iteration for G groups processed column by column: bin masses by a lookup in the chart, the chain rule through the density, the mass gradient by tail sums, the base optimizer on the log-masses (Adam, with both moments kept in mass coordinates), the multiplicative update of the masses, then prefix sums and the quantile function back to thresholds; the quantile table of a hidden layer follows a moving average of batch quantiles.">
</p>
<p align="center"><i><b>Figure 1. BinMass at a glance.</b> Top: K = 2 thresholds cut the law of X into three masses. In mass coordinates s = clr(m) a step is a centred shift, and on the Fisher sphere of 2√m a curve (schematic); the quantile function returns ordered thresholds. Middle: condition numbers after diagonal scaling, for any K. Bottom: one iteration on G groups; any first-order optimizer gives the direction d, here Adam.</i></p>

## 📌 At a Glance

| | |
| :-- | :-- |
| **Problem** | Train a group of ordered thresholds $`t_1<\dots<t_K`$ on a scalar variable $`X`$ jointly with the rest of a model: the knots of a spline, the cutpoints of an ordinal model, the edges of learned bins. |
| **Method** | `BinMass`: a chart $`F`$ of $`X`$ (a smoothed distribution function, stored as a quantile table and estimated online) maps the thresholds to the masses $`m`$ of the $`K+1`$ bins. A base optimizer (Adam in the paper) runs on the centred log-masses $`s=\mathrm{clr}(m)`$, its direction becomes a multiplicative step on the masses, and the thresholds come back as $`t_j=Q(\sum_{i<j}m_i)`$ with $`Q=F^{-1}`$. |
| **Key quantity** | The bin masses. Their log-ratios are the natural parameters of bin membership, whose Fisher metric is the only geometry compatible with splitting and merging bins (Chentsov's theorem). |
| **Guarantees** | Ordered iterates for every step size; a step of size $`\eta`$ along a direction bounded by $`C`$ changes every mass by a factor in $`[e^{-2C\eta},e^{2C\eta}]`$, with $`C=C_\beta`$ for Adam; exact equivariance under increasing changes of variables; Fisher condition number below 2 against $`\Theta(K^2)`$ in raw coordinates; far thresholds return in logarithmic time; the Adam stationarity rate with charts estimated online. |
| **Evidence** | Single runs of 2000 epochs. Kolmogorov–Arnold networks on 51 regression tasks: BinMass has the lowest average test RMSE, 9% below Adam on raw knots on the Feynman equations and 3% over all tasks, and never reorders a knot, while raw Adam reorders knots about 10⁴ times per run. Ordinal regression on six OpenML data sets: with about 200 classes Adam on raw cutpoints ends with up to 12% higher test NLL than BinMass, and on Kin8nm the gap grows to 15% at 500 and 1000 classes, where raw Adam ends no better than fixed cutpoints. |
| **What is included** | The installable package, the training code of every run with its job list, the logged record of every run, a script that recomputes every result table from these records, and tests that check the theory numerically. |
| **Fast check** | `python -m pytest tests -q` (10 tests, a few seconds) and `python examples/quickstart.py` (CPU, a few seconds). |
| **Full reproduction** | `bash scripts/reproduce_ordinal.sh`, `bash scripts/reproduce_kan.sh` and `bash scripts/reproduce_controlled.sh`, then `python experiments/summarize.py`. |

## 🧩 Method

**Charts and mass coordinates.** A chart is a smoothed distribution function $`F`$ of $`X`$, an increasing
bijection $`\mathbb R\to(0,1)`$ with density $`p`$ and quantile function $`Q=F^{-1}`$. It sends ordered thresholds
$`t_1<\dots<t_K`$ to the masses of the $`K+1`$ bins, a point of the open probability simplex,

```math
m_0=F(t_1),\qquad m_i=F(t_{i+1})-F(t_i),\qquad m_K=1-F(t_K),
```

and the mass coordinates of $`t`$ are the centred log-masses

```math
s=\mathrm{clr}(m),\qquad t_j=Q\Bigl(\textstyle\sum_{i<j}\mathrm{softmax}(s)_i\Bigr).
```

Two thresholds that merge, and a threshold that leaves the data, both send a log-mass to $`-\infty`$: the boundary
of the set of ordered thresholds lies at infinite distance.

**One step.** With the raw gradient $`g=\nabla_t\ell`$, a base optimizer $`\mathcal A`$ and the step size $`\eta`$, one
BinMass step has four parts (Figure 1, bottom):

```math
\begin{aligned}
h_j&=g_j/p(t_j),\qquad H_i=\textstyle\sum_{j>i}h_j,\qquad \gamma=m\odot\bigl(H-\langle m,H\rangle\mathbf 1\bigr) &&\text{(1) mass gradient}\\
d&=\mathcal A(\gamma),\qquad\text{for Adam } d=\hat\mu/\bigl(\sqrt{\hat\nu}+\epsilon\bigr)\text{ with the moments of }\gamma &&\text{(2) base optimizer}\\
m_i&\leftarrow m_i\,e^{-\eta d_i}\big/\textstyle\sum_l m_le^{-\eta d_l} &&\text{(3) step on the masses}\\
t_j&\leftarrow Q\bigl(\textstyle\sum_{i<j}m_i\bigr) &&\text{(4) back to thresholds}
\end{aligned}
```

The mass gradient $`\gamma=I(m)H`$, with $`I(m)=\mathrm{diag}(m)-mm^\top`$, is the exact gradient of the loss in
mass coordinates, and the state of the base optimizer lives in $`\mathbb R^{K+1}`$. Beyond the base optimizer, a step
costs one table search, two cumulative sums and one evaluation of $`Q`$ per group, $`O(K\log M)`$ operations. The
package implements Adam as the base optimizer, the configuration of every experiment in the paper.

**Tabulated charts.** $`F`$ is stored as $`M=64`$ quantiles at the levels $`(r-\tfrac12)/M`$. Between table points
$`F`$ is linear; beyond them it has Cauchy-type tails, so a threshold at distance $`D`$ from the data keeps a log-mass
close to $`-\log D`$ and comes back in $`O(\log D)`$ steps. The first layer of a network gets its table once, from the
training inputs; hidden layers and latent variables follow their inputs by an exponential moving average of batch
quantile tables with weight $`\rho=0.01`$. Masses are floored at $`10^{-6}`$.

**Baselines in the code.** `KnotOptimizer(mode=...)` implements all methods of the paper: `fixed` (fixed grid),
`raw` (Adam on the thresholds, then sorting and a minimal-gap projection), `width` (Adam on the first threshold and the
logarithms of the gaps) and `quantile` (BinMass, with the masses read through the quantile chart). The grid refresh of
KANs, which resets the knots to quantiles of the current inputs every 20 epochs, is the `--knots refresh` option of
`binmass.train`.

## 📐 Theory at a Glance

The paper proves every statement in a theory appendix of about 200 pages.

| Property | BinMass | Adam on raw thresholds |
| :-- | :-- | :-- |
| Order of the thresholds | kept for every step size | restored by sorting or a projection |
| Change of a bin mass per step | a factor in $`[e^{-2C_\beta\eta},e^{2C_\beta\eta}]`$ | unbounded: a bin can empty in one step |
| Units of $`X`$ | equivariant under every increasing change of variables | equivariant under shifts only |
| Fisher condition number after diagonal scaling | $`\kappa_s<2`$ for every $`K`$ and every mass vector | $`\kappa_t\ge\tfrac1r\cot^2\tfrac{\pi}{2K+2}=\Theta(K^2)`$ |
| Threshold that must reach the level $`1-\delta`$ of a Lomax tail | $`\lceil\log((1-\delta)/\delta)/(2\eta)\rceil`$ steps | $`\Omega(\delta^{-1/\alpha}/\eta)`$ steps |
| Threshold beyond the chart table at distance $`D`$ | returns in $`O(\log D)`$ steps | returns in $`\Omega(D/\eta)`$ steps |

Here $`r=m_{\max}/m_{\min}`$ and $`C_\beta=(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}`$ bounds an Adam
direction. BinMass also attains the stationarity rate of Adam when its charts are estimated while it runs.
The losses of ordinal models, splines and bins see a threshold through the masses on its two sides. Losses
that see each threshold only through its own level, such as a pinball loss for one quantile per threshold, are the
dual case, in which raw coordinates are the better conditioned ones; the paper proves both sides of this duality.

## 📊 Results

<p align="center">
  <img src="assets/binmass_results.png" width="100%" alt="Three panels. (a) Kolmogorov-Arnold networks on 51 regression tasks: test RMSE relative to the fixed uniform grid, geometric mean; BinMass 0.70, Adam on raw knots 0.72, Adam on log-gaps 0.85, uniform grid 1.00, grid refresh 1.03, equal-mass grid 1.34. (b) Final knots of one first-layer spline on Feynman I.44.4: Adam on raw knots stacks knots on one point and moves three knots beyond the inputs, leaving 5 of 10 intervals empty; BinMass leaves none empty. (c) Ordinal regression on Kin8nm: the excess test NLL of Adam on raw cutpoints over BinMass grows from about 1% at 10 classes to 15% at 500 and 1000 classes, while Adam on log-gaps stays within about 1%.">
</p>
<p align="center"><i><b>Figure 2. Results at a glance.</b> (a) Kolmogorov–Arnold networks: test RMSE relative to the fixed uniform grid, geometric mean over 51 regression tasks. (b) Final knots of one first-layer spline for Adam on raw knots and for BinMass. (c) Ordinal regression on Kin8nm: excess test NLL of Adam on raw cutpoints and on log-gaps over BinMass as the number of classes grows.</i></p>

Every configuration is trained once for 2000 epochs. For every task and method the step size of the thresholds is
selected on validation, and the reported number is the test metric at the epoch with the best validation metric.
`python experiments/summarize.py` recomputes every table below from the records in [`results/`](results).

**Kolmogorov–Arnold networks.** KANs with cubic splines on 10 intervals (11 learned knots per input) on 51
regression tasks: 24 Feynman equations, the 15 special functions of the KAN benchmark and 12 synthetic functions.
Test RMSE divided by that of the fixed uniform grid, geometric mean over the tasks of each suite (lower is better).

| Method | Feynman (24) | Special (15) | Synthetic (12) | All (51) | Wins | Knot crossings | Empty intervals |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Fixed uniform grid | 1.00 | 1.00 | 1.00 | 1.00 | 4 | 0 | 0% |
| Fixed equal-mass grid | 1.30 | 1.37 | 1.38 | 1.34 | 1 | 0 | 0% |
| Grid refresh | 1.27 | 0.90 | 0.79 | 1.03 | 11 | 0 | 0% |
| Adam, log-gaps | 0.89 | 0.83 | 0.80 | 0.85 | 5 | 0 | 1% |
| Adam, raw | 0.82 | 0.86 | **0.46** | 0.72 | 14 | 1.3·10⁴ | 14% |
| **BinMass** | **0.75** | **0.80** | 0.51 | **0.70** | **16** | 0 | 1% |
| *BinMass vs. Adam, raw* | −9% | −6% | +12% | −3% | +2 | −100% | −93% |

<sub>Wins: tasks on which the method has the lowest test RMSE. Knot crossings: median number of knot reorderings per
run. Empty intervals: first-layer knot intervals without training inputs at the end of training.</sub>

BinMass has the lowest average error on the Feynman equations, on the special functions and over all tasks,
and the most wins. It never reorders a knot, while raw Adam reorders knots a median of 1.3·10⁴ times per run and
leaves 14% of the first-layer intervals without data. Raw Adam is better on the synthetic suite, whose kinks and steps
need several knots at one point: there the loss sees each knot through its own level, the case in which the paper
proves raw coordinates to be the better conditioned ones.

**Ordinal regression.** A cumulative-logit model with a two-layer perceptron score on six OpenML regression data
sets cut into about 50 and about 200 classes of equal frequency, and on the seven grades of wine quality. Test
negative log-likelihood (nats, lower is better); C is the number of classes, and the last rows give the change of
every method against Adam on raw cutpoints, geometric mean over the data sets.

| Data set | C | Fixed | Adam, raw | Adam, log-gaps | **BinMass** |
| :-- | --: | --: | --: | --: | --: |
| California | 49 | 3.400 | **2.970** | 2.981 | 2.977 |
|  | 191 | 4.699 | 4.346 | 4.290 | **4.282** |
| House-16H | 44 | 3.273 | 2.953 | 2.946 | **2.945** |
|  | 173 | 4.530 | 4.231 | 4.166 | **4.156** |
| Kin8nm | 50 | 3.372 | 2.545 | 2.554 | **2.526** |
|  | 200 | 4.755 | 4.370 | 3.912 | **3.900** |
| Sulfur | 50 | 3.432 | **2.950** | **2.950** | 2.961 |
|  | 200 | 4.810 | 4.323 | **4.299** | 4.323 |
| Superconduct | 50 | 3.391 | **2.753** | 2.766 | 2.786 |
|  | 199 | 4.765 | 4.216 | **4.118** | 4.122 |
| Miami housing | 50 | 3.338 | **2.482** | 2.505 | 2.507 |
|  | 163 | 4.589 | 3.789 | 3.543 | **3.537** |
| Wine quality | 7 | 1.915 | **1.030** | 1.034 | 1.035 |
| *Change against Adam, raw, C ≈ 50* |  | +22% | 0% | 0% | 0% |
| *Change against Adam, raw, C ≈ 200* |  | +11% | 0% | −4% | −4% |

With about 50 classes every class holds many points and the three learned methods agree. With about 200 classes raw
Adam falls behind BinMass on five of six data sets. On Kin8nm the gap grows with the number of classes; at 1000
classes raw Adam ends no better than fixed cutpoints, while BinMass reaches its best validation loss within 140
epochs for every number of classes:

| Classes | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Excess test NLL of Adam, raw | +1.3% | +0.4% | +0.8% | +3.5% | +12.1% | +15.4% | +15.3% |
| Excess test NLL of Adam, log-gaps | +0.7% | +1.0% | +1.1% | +0.7% | +0.3% | +0.3% | +0.1% |
| Best epoch of Adam, raw | 180 | 180 | 140 | 340 | 580 | 960 | 1600 |
| Best epoch of **BinMass** | 140 | 140 | 120 | 120 | 120 | 120 | 140 |

**Controlled problems and ablations.** With exact charts, one step size of BinMass reaches the same final KL to
the target masses of 16 or 64 cutpoints under seven laws of the latent variable, from a uniform to a Pareto law,
while the best KL of raw Adam varies by a factor of 11 (16 cutpoints) and 316 (64 cutpoints) across the laws. One
threshold reaches the level 1 − 10⁻⁴ of a Pareto law from its median in 314 steps of BinMass and in 21,505
steps of raw Adam. On the KAN benchmark the settings of the chart matter little, while starting from the
equal-mass grid of the initial inputs instead of the uniform grid raises the test RMSE of both BinMass and raw
Adam by about a quarter:

| Variant | Ratio | Better | Worse |
| :-- | --: | --: | --: |
| **BinMass** (default) | 1.00 | 0 | 0 |
| Chart table with M = 16 levels (default 64) | 0.96 | 27 | 21 |
| Chart table with M = 256 levels | 1.03 | 23 | 23 |
| Chart weight ρ = 0.001 (default 0.01) | 0.96 | 23 | 19 |
| Chart weight ρ = 0.1 | 1.05 | 19 | 29 |
| Adam on the natural gradient γᵢ/mᵢ | 1.01 | 29 | 17 |
| Start from the equal-mass grid | 1.26 | 16 | 33 |
| Adam, raw knots: start from the equal-mass grid | 1.27 | 19 | 29 |

<sub>Ratio: test RMSE of the variant divided by that of the default configuration (for the last row, of raw Adam),
geometric mean over the 51 tasks. Better, worse: tasks on which the variant is more than 3% better or worse.</sub>

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_communality.git
cd manifold_communality

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[experiments,test]"
```

`pip install -e .` alone installs the optimizer with its two dependencies, PyTorch and NumPy. The `experiments`
extra adds SciPy, scikit-learn and pandas for the data and the runs.

## 🚀 Quick Start

BinMass works on any module that holds groups of ordered thresholds as a `(G, K)` parameter `knots`, has a
`set_knots(t)` method and stores the latest `(n, G)` values of the variables the groups cut in `last_input`. The
package provides such modules for generic thresholds (`Thresholds`), KAN layers (`binmass.kan.KANLayer`) and
ordinal cutpoints (`binmass.ordinal.Cutpoints`). The example below trains the 49 cutpoints of a 50-class ordinal
regression ([`examples/quickstart.py`](examples/quickstart.py)):

```python
import torch
from binmass import BinMass, Thresholds

net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
cuts = Thresholds(torch.logit(torch.arange(1, C) / C))     # K = C - 1 cutpoints at equal masses
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)         # the rest of the model
qopt = BinMass([cuts], lr=1e-2)                            # the thresholds, in mass coordinates

def latent_sample(x):                                      # values of the variable the cutpoints cut
    eta = net(x).squeeze(-1).detach().double()
    return (eta + torch.logit(torch.rand_like(eta).clamp(1e-6, 1 - 1e-6))).unsqueeze(1)

qopt.fit_charts({0: latent_sample(X)})                     # chart of module 0 from a sample
for x, y in loader:
    loss = nll(net(x).squeeze(-1), cuts.knots[0], y)       # cumulative-logit likelihood
    opt.zero_grad(); qopt.zero_grad()
    loss.backward()
    cuts.last_input = latent_sample(x)                     # the chart follows the data
    opt.step(); qopt.step()
```

For a KAN, pass the knot layers, `BinMass(model.knot_layers(), lr=1e-2)`, fit the charts on a sample of the
inputs of every layer and call `model.set_record(True)`, so that every layer keeps its latest inputs;
`python -m binmass.train --task feyn:I.6.20 --knots quantile --knot_lr 1e-2` does all of this.

## 🧪 Reproducing the Experiments

```bash
python experiments/prepare_data.py          # OpenML data sets -> data/tabular/ (see data/DATA_INSTRUCTIONS.md)
bash scripts/reproduce_ordinal.sh           # 91 + 35 runs, CPU
GPUS=0,1 bash scripts/reproduce_kan.sh      # 561 + 357 runs; without GPUS they run on WORKERS CPU processes
bash scripts/reproduce_controlled.sh        # controlled problems with exact charts, CPU, a few minutes
python experiments/summarize.py             # every result table, recomputed from results/
```

Every run is one line of a job list in [`experiments/jobs/`](experiments/jobs), a command of the form
`python -m binmass.<train|ordinal> <arguments> --out results/<grid>/<task>/<run>.json`.
[`experiments/run_jobs.py`](experiments/run_jobs.py) runs a list in parallel from the repository root and skips
every run whose record exists, so an interrupted grid resumes where it stopped.

| Experiment | Job list | Runs | Grid |
| :-- | :-- | --: | :-- |
| Ordinal regression | `ordinal_final.txt` | 91 | 13 (data set, classes) pairs; fixed, raw, log-gaps, BinMass; cutpoint step sizes $`\{10^{-2},3\cdot10^{-2}\}`$ |
| Number of classes | `ordinal_classes.txt` | 35 | Kin8nm with 10, 20, 100, 500 and 1000 classes |
| KAN regression | `kan_final.txt` | 561 | 51 tasks; uniform grid, equal-mass grid, grid refresh, raw, log-gaps, BinMass; knot step sizes |
| KAN ablations | `kan_ablation*.txt` | 357 | table size $`M`$, chart weight $`\rho`$, natural-gradient scaling, initialization |
| Controlled problems | `scripts/reproduce_controlled.sh` | – | Fisher condition numbers; cutpoints under seven laws; a far threshold |

All runs last 2000 epochs with a cosine schedule. Every reported number is the test metric at the epoch with the
best validation metric, and the step size of the thresholds is selected on validation for every task and method.

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check that

- the closed-form mass gradient $`\gamma=I(m)H`$ equals the autograd gradient in mass coordinates;
- the thresholds stay strictly ordered after steps of size 50;
- one step of size $`\eta`$ changes every mass by a factor in $`[e^{-2\eta},e^{2\eta}]`$ (first Adam step);
- BinMass commutes with an increasing affine change of variables when the chart is transported;
- the Fisher condition number in mass coordinates obeys $`\kappa\le\min\{\frac{1-m_{\min}}{1-m_{\max}},2(1-m_{\min})\}<2`$;
- in raw coordinates it equals $`\cot^2\frac{\pi}{2K+2}`$ at equal masses for every law;
- the chart round-trips, its density matches finite differences and the B-splines form a partition of unity.

## 📁 Repository Structure

```text
.
├── src/binmass/
│   ├── quantile.py        # QuantileChart: tabulated charts, masses, levels, densities, quantile function
│   ├── optim.py           # BinMass, KnotOptimizer (fixed, raw, log-gaps, quantile), Thresholds
│   ├── kan.py             # KAN layers whose knots are parameters
│   ├── train.py           # KAN training entry point (python -m binmass.train)
│   ├── ordinal.py         # ordinal regression entry point (python -m binmass.ordinal)
│   ├── data.py            # data loaders and synthetic functions
│   ├── feynman.py         # Feynman equations
│   └── special.py         # special functions
├── experiments/
│   ├── jobs/              # job lists of every grid in the paper
│   ├── run_jobs.py        # parallel runner (CPU or GPUs), resumable
│   ├── prepare_data.py    # downloads the OpenML data sets
│   ├── controlled.py      # controlled problems with exact charts
│   ├── fisher_kappa.py    # Fisher condition numbers at equal masses
│   ├── summarize.py       # result tables from the records in results/
│   └── bench.py           # cost per step
├── results/               # one JSON record per run: kan/, kan_ablation/, ordinal/, controlled/
├── scripts/               # reproduction entry points
├── examples/quickstart.py
├── tests/
├── assets/                # README figures
├── data/DATA_INSTRUCTIONS.md
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Release.** Source code, job lists, configuration defaults and runnable entry points are tracked here.
- **Runs.** Each configuration is one run of 2000 epochs; the record stores its arguments, its learning curves, the
  best epoch, the final thresholds and diagnostics such as knot crossings and empty intervals.
- **Data.** Data sets are downloaded by `experiments/prepare_data.py` and are not tracked. The Feynman, special and
  synthetic tasks are generated by the package.
- **Reporting.** Every result table is recomputed from the records in `results/` by `experiments/summarize.py`;
  the selection rule (validation step size, validation epoch) is applied in that script.

## 📝 Citation

```bibtex
@inproceedings{binmass2027,
  title     = {BinMass: Optimizing Ordered Thresholds through the Histogram of the Data},
  author    = {Anonymous Authors},
  booktitle = {Under review at the International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
