<div align="center">

<h1>BinMass: Optimizing Ordered Thresholds<br>through the Histogram of the Data</h1>

<p>
  <b>Anonymous Authors</b><br>
  <i>Under review at ICML 2027</i>
</p>

<p>
  <a href="#installation"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="#installation"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold_communality/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_communality/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6e7781"></a>
</p>

<p>
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#getting-started"><b>Getting Started</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/binmass_overview.png" width="100%" alt="Top: two ordered thresholds cut a density into three masses; the chart maps them to the mass coordinates s = clr(m), where one step is a centred shift on a plane and, under the Fisher embedding 2 sqrt(m), a curve on the sphere (schematic); the quantile function maps the new masses back to ordered thresholds. A row of condition numbers after diagonal scaling: of order K squared for raw thresholds and 1 for mass coordinates at equal masses, below 2 for any masses. Bottom: one iteration for G groups processed column by column: bin masses by a lookup in the chart, the chain rule through the density, the mass gradient by tail sums, the base optimizer on the log-masses (Adam, with both moments kept in mass coordinates), the multiplicative update of the masses, then prefix sums and the quantile function back to thresholds; the quantile table of a hidden layer follows a moving average of batch quantiles.">
</p>
<p align="center"><sub><b>Figure 1. BinMass at a glance.</b> <i>Top:</i> <i>K</i>&nbsp;=&nbsp;2 thresholds cut the law of <i>X</i> into three masses. A step is a centred shift in mass coordinates <i>s</i>&nbsp;=&nbsp;clr(<i>m</i>) and a curve on the Fisher sphere of 2√<i>m</i> (schematic); the quantile function returns ordered thresholds. <i>Middle:</i> condition numbers after diagonal scaling, for any <i>K</i>. <i>Bottom:</i> one iteration on <i>G</i> groups; any first-order optimizer gives the direction <i>d</i>, here Adam.</sub></p>

> **TL;DR.** BinMass optimizes ordered thresholds, such as spline knots, ordinal cutpoints and bin edges, in the
> centred log-masses of the histogram they induce on the data. No step can reorder them, the update does not depend
> on the units of the data, and the Fisher information stays well conditioned however many thresholds there are.

## Overview

Many models split a scalar variable at learned thresholds that must stay in order: the spline knots of
Kolmogorov–Arnold networks (KANs), the cutpoints of ordinal regression, the edges of learned bins and the levels of
quantizers. Gradient steps on the raw threshold values ignore where the data lie. In dense regions a step can reorder
thresholds and empty bins, in sparse regions it barely moves them, and its size depends on the units of the data.

A group of thresholds carries the same information as the histogram it induces on the data, that is, the masses
between consecutive thresholds under a smoothed distribution function. **BinMass** optimizes the thresholds in the
centred log-masses of this histogram and wraps any first-order optimizer: the direction of the base optimizer becomes
a multiplicative step on the masses, and the quantile function maps the masses back to thresholds, at a cost linear
in their number.

- **Order by construction.** No step of any size can reorder the thresholds or empty a bin, so there is no need for
  sorting, projections or step caps.
- **Bounded steps.** A step of size $`\eta`$ changes each mass by at most a factor $`e^{2C\eta}`$ up or down, where
  $`C`$ bounds the entries of the direction ($`C_\beta`$ for Adam).
- **Units do not matter.** The iterates commute with every increasing change of variable, so one step size serves
  every layer and every data set.
- **Well conditioned.** After diagonal scaling, the Fisher information has condition number below 2 for any number
  of thresholds, against $`\Theta(K^2)`$ for raw thresholds.
- **Drop-in.** Any first-order optimizer supplies the direction (Adam in all experiments), at $`O(K\log M)`$ extra
  operations per group.

With Adam as the base optimizer, BinMass has the lowest average test error on 51 KAN tasks and never reorders a knot,
while Adam on raw knots reorders them $`1.3\cdot10^4`$ times per run. The gain grows as more thresholds share the
data: with 1000 ordinal classes, Adam on raw cutpoints ends with a 15% higher test negative log-likelihood and needs
eleven times as many epochs.

## Method

**Mass coordinates.** A *chart* is a smoothed distribution function $`F`$ of the variable $`X`$, an increasing
bijection $`\mathbb R\to(0,1)`$ with density $`p`$ and quantile function $`Q=F^{-1}`$. It maps $`K`$ ordered
thresholds $`t_1\lt \dots\lt t_K`$ to the masses of their $`K+1`$ bins, a point of the open probability simplex:

```math
m_0=F(t_1),\qquad m_i=F(t_{i+1})-F(t_i)\quad(1\le i\lt K),\qquad m_K=1-F(t_K).
```

The mass coordinates are the centred log-masses, and the quantile function recovers the thresholds:

```math
s_i=\log m_i-\frac{1}{K+1}\sum_{r=0}^{K}\log m_r,\qquad t_j=Q\Bigl(\sum_{i\lt j}\mathrm{softmax}(s)_i\Bigr).
```

Two thresholds that meet, or a threshold that leaves the data, send a log-mass to $`-\infty`$: in mass coordinates
the boundary of the set of ordered thresholds lies at infinite distance.

**One iteration.** Backpropagation gives the raw gradient $`g=\nabla_t\ell`$. BinMass turns it into the exact
gradient in mass coordinates, passes that to the base optimizer $`\mathcal A`$ and takes a multiplicative step on the
masses:

```math
\begin{aligned}
\text{mass gradient}\qquad & \gamma=I(m)\,H,\qquad H_i={\textstyle\sum_{j\gt i}}\,g_j/p(t_j),\qquad I(m)=\mathrm{diag}(m)-mm^\top\\[3pt]
\text{direction}\qquad & d=\mathcal A(\gamma),\qquad\text{for Adam: } d=\hat\mu/\bigl(\sqrt{\hat\nu}+\epsilon\bigr)\\[3pt]
\text{step on the masses}\qquad & m\leftarrow m\odot e^{-\eta d}\big/\langle m,e^{-\eta d}\rangle\\[3pt]
\text{back to thresholds}\qquad & t_j\leftarrow Q\bigl({\textstyle\sum_{i\lt j}}\,m_i\bigr)
\end{aligned}
```

The moments of Adam are kept in mass coordinates, a vector in $`\mathbb R^{K+1}`$ per group that needs no correction
when the chart moves. Beyond the base optimizer, a step costs one table search, two cumulative sums and one
evaluation of $`Q`$ per group, $`O(K\log M)`$ operations in all.

**Charts from data.** $`F`$ is stored as a table of $`M=64`$ quantiles at the levels $`(r-\tfrac12)/M`$. Between
table points $`F`$ is linear; beyond them it has Cauchy-type tails, so a threshold at distance $`D`$ beyond the table
keeps a log-mass close to $`-\log D`$ and comes back in $`O(\log D)`$ steps. The first layer of a network gets its
table once, from the training inputs; hidden layers and latent variables follow their inputs through an exponential
moving average of batch quantile tables with weight $`\rho=0.01`$. Masses are floored at $`10^{-6}`$.

**Baselines.** `KnotOptimizer(mode=...)` implements every method of the paper: `fixed` (thresholds not trained),
`raw` (Adam on the thresholds, then sorting and a minimal-gap projection), `width` (Adam on the first threshold and
the log-gaps) and `quantile` (BinMass). The KAN grid refresh, which resets the knots to equal masses of the current
inputs every 20 epochs, is the option `--knots refresh` of `binmass.train`.

## Theory

Every statement is proved in the appendix of the paper, about 250 pages long. The table compares the three
coordinate systems of the experiments, all trained by Adam.

| | Raw $`t`$ | Log-gaps $`y`$ | **Mass $`s`$ (BinMass)** |
| :-- | :-: | :-: | :-: |
| Every step keeps the order | ✗ | ✓ | ✓ |
| Equivariant under | shifts $`x+c`$ | shifts $`x+c`$ | every increasing $`\phi`$ |
| Largest change of a mass in one step | unbounded | unbounded | factor $`e^{2C_\beta\eta}`$ |
| Condition number of a mass loss | $`\Theta(K^2)`$ | $`K+1`$ | $`1`$ |
| Condition number of a level loss | $`1`$ | $`\Omega(K^2)`$ | $`\Omega(K^2)`$ |
| Steps back from distance $`D`$ | $`\Omega(D/\eta)`$ | $`\Omega(D/\eta)`$ | $`O(\eta^{-1}\log D)`$ |
| Operations per step | $`O(K\log K)`$ | $`O(K)`$ | $`O(K\log M)`$ |

<sub>Condition numbers after diagonal scaling at equal masses $`\bar m`$, for the mass loss
$`\mathrm{KL}(\bar m\,\Vert\,m)`$ and the level loss $`\frac12\Vert u-\bar u\Vert^2`$ in the levels $`u_j=F(t_j)`$;
log-gaps under a uniform law. $`C_\beta=(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}`$ bounds the entries of
an Adam direction.</sub>

- **Uniqueness.** Up to scale, the Fisher metric of bin membership is the only metric under which inserting a
  threshold preserves lengths and deleting one never increases them, an ordered form of Chentsov's theorem.
- **Conditioning for every mass vector.** $`\kappa_s(m)\lt 2`$, while
  $`\kappa_t(m)\ge r_m^{-1}\cot^2\frac{\pi}{2K+2}`$ with $`r_m=m_{\max}/m_{\min}`$, and no diagonal preconditioner
  does better on raw thresholds.
- **Convergence.** With charts estimated while it runs, BinMass attains the stationarity rate of Adam, and the
  moving-average table tracks a drifting input law with an explicit trade-off between lag and noise.
- **Duality.** Losses that see each threshold only through its own level, such as pinball losses, are the dual
  case, in which raw coordinates are the better conditioned ones.

## Results

<p align="center">
  <img src="assets/binmass_results.png" width="100%" alt="Three panels. (a) Kolmogorov-Arnold networks on 51 regression tasks: test RMSE relative to the fixed uniform grid, geometric mean; BinMass 0.70, Adam on raw knots 0.72, Adam on log-gaps 0.85, uniform grid 1.00, grid refresh 1.03, equal-mass grid 1.34. (b) Final knots of one first-layer spline on Feynman I.44.4: Adam on raw knots stacks knots on one point and moves three knots beyond the inputs, leaving 5 of 10 intervals empty; BinMass leaves none empty. (c) Ordinal regression on Kin8nm: the excess test NLL of Adam on raw cutpoints over BinMass grows from about 1% at 10 classes to 15% at 500 and 1000 classes, while Adam on log-gaps stays within about 1%.">
</p>
<p align="center"><sub><b>Figure 2. Results at a glance.</b> (a) Kolmogorov–Arnold networks: test RMSE relative to the fixed uniform grid, geometric mean over 51 regression tasks. (b) Final knots of one first-layer spline for Adam on raw knots and for BinMass. (c) Ordinal regression on Kin8nm: excess test NLL of Adam on raw cutpoints and on log-gaps over BinMass as the number of classes grows.</sub></p>

> [!NOTE]
> Every configuration is trained once for 2000 epochs. The step size of the thresholds is selected on validation
> data for every task and method, the test metric is read at the epoch of the best validation metric, and we count a
> difference as meaningful when it exceeds 3%. `python experiments/summarize.py` recomputes every table below from
> the run records in [`results/`](results).

### Kolmogorov–Arnold networks

KANs with cubic splines and 11 learned knots per input on 51 regression tasks: 24 Feynman equations, 15 special
functions and 12 synthetic functions. Test RMSE divided by that of the fixed uniform grid, geometric mean over the
tasks of each suite (lower is better).

| Method | Feynman<br>(24) | Special<br>(15) | Synthetic<br>(12) | All<br>(51) | Wins | Knot<br>crossings | Empty<br>intervals |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Uniform grid | 1.00 | 1.00 | 1.00 | 1.00 | 4 | 0 | 0% |
| Equal-mass grid | 1.30 | 1.37 | 1.38 | 1.34 | 1 | 0 | 0% |
| Grid refresh | 1.27 | 0.90 | 0.79 | 1.03 | 11 | 0 | 0% |
| Adam, log-gaps | 0.89 | 0.83 | 0.80 | 0.85 | 5 | 0 | 1% |
| Adam, raw | 0.82 | 0.86 | **0.46** | 0.72 | 14 | 1.3·10⁴ | 14% |
| **BinMass** | **0.75** | **0.80** | 0.51 | **0.70** | **16** | 0 | 1% |
| *Change against Adam, raw* | −9% | −6% | +12% | −3% | +2 | −100% | −93% |

<sub>Wins: tasks on which the method has the lowest test RMSE. Knot crossings: median number of knot reorderings per
run. Empty intervals: share of first-layer knot intervals without training inputs at the end of training.</sub>

BinMass has the lowest average error on the Feynman equations, on the special functions and over all tasks, and the
most wins. It never reorders a knot, while raw Adam reorders knots a median of $`1.3\cdot10^4`$ times per run and
leaves 14% of the first-layer intervals without data. Raw Adam is better on the synthetic suite, whose kinks and
steps need several knots at one point; there the loss sees each knot through its own level, the case in which raw
coordinates are the better conditioned ones.

### Ordinal regression

A cumulative-logit model with a two-layer perceptron score on six OpenML regression data sets, cut into about 50 and
about 200 classes of equal frequency, and on the seven grades of wine quality. Test negative log-likelihood in nats
(lower is better); $`C`$ is the number of classes, and the last two rows give the change of each method against Adam
on raw cutpoints, geometric mean over the data sets.

| Data set | *C* | Fixed | Adam, raw | Adam, log-gaps | **BinMass** |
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

With about 50 classes every class holds many points, and the three learned methods agree. With about 200 classes
BinMass lowers the test NLL of raw Adam by 4% on average and is best on four of the six data sets. On Kin8nm the gap
grows with the number of classes: at 1000 classes raw Adam ends no better than fixed cutpoints and reaches its best
validation loss only at epoch 1600, while BinMass gets there by epoch 140 for every number of classes.

| Classes on Kin8nm | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Excess test NLL of Adam, raw | +1.3% | +0.4% | +0.8% | +3.5% | +12.1% | +15.4% | +15.3% |
| Excess test NLL of Adam, log-gaps | +0.7% | +1.0% | +1.1% | +0.7% | +0.3% | +0.3% | +0.1% |
| Best epoch of Adam, raw | 180 | 180 | 140 | 340 | 580 | 960 | 1600 |
| Best epoch of **BinMass** | 140 | 140 | 120 | 120 | 120 | 120 | 140 |

### Controlled problems and ablations

With exact charts, one step size of BinMass reaches the same final KL to the target masses of 16 or 64 cutpoints
under seven laws of the latent variable, from a uniform to a Pareto law, while the best KL of raw Adam varies across
the laws by a factor of 11 with 16 cutpoints and of 316 with 64. One threshold reaches the level $`1-10^{-4}`$ of a
Pareto law from its median in 314 steps of BinMass and in 21,505 steps of raw Adam. On the KAN benchmark the settings
of the chart matter little, while starting from the equal-mass grid of the initial inputs instead of the uniform grid
raises the test RMSE of both BinMass and raw Adam by about a quarter.

<details>
<summary><b>Ablations on the KAN benchmark</b></summary>
<br>

| Variant | Ratio | Better | Worse |
| :-- | --: | --: | --: |
| **BinMass** (default) | 1.00 | 0 | 0 |
| Chart table with *M* = 16 levels (default 64) | 0.96 | 27 | 21 |
| Chart table with *M* = 256 levels | 1.03 | 23 | 23 |
| Chart weight *ρ* = 0.001 (default 0.01) | 0.96 | 23 | 19 |
| Chart weight *ρ* = 0.1 | 1.05 | 19 | 29 |
| Adam on the natural gradient *γᵢ*/*mᵢ* | 1.01 | 29 | 17 |
| Start from the equal-mass grid | 1.26 | 16 | 33 |
| Adam, raw knots: start from the equal-mass grid | 1.27 | 19 | 29 |

<sub>Ratio: test RMSE of the variant divided by that of the default configuration (for the last row, of raw Adam),
geometric mean over the 51 tasks. Better, worse: tasks on which the variant is more than 3% better or worse.</sub>

</details>

## Getting Started

### Installation

```bash
git clone https://github.com/Hik289/manifold_communality.git
cd manifold_communality
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[experiments,test]"
```

`pip install -e .` alone installs the optimizer with its two dependencies, PyTorch and NumPy. The `experiments` extra
adds SciPy, scikit-learn and pandas for the data and the runs.

### Quick start

BinMass trains any module that holds groups of ordered thresholds as a `(G, K)` parameter `knots`, has a
`set_knots(t)` method and keeps in `last_input` the latest `(n, G)` values of the variables the groups cut. The
package provides such modules for generic thresholds (`binmass.Thresholds`), KAN layers (`binmass.kan.KANLayer`) and
ordinal cutpoints (`binmass.ordinal.Cutpoints`). The example below trains the 49 cutpoints of a 50-class ordinal
regression; [`examples/quickstart.py`](examples/quickstart.py) is the complete script and runs on a CPU in about ten
seconds.

```python
import torch
from binmass import BinMass, Thresholds

net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
cuts = Thresholds(torch.logit(torch.arange(1, C) / C))    # C - 1 cutpoints at equal masses
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)        # the rest of the model
qopt = BinMass([cuts], lr=1e-2)                           # the cutpoints, in mass coordinates

def latent_sample(x):                                     # the variable the cutpoints cut
    eta = net(x).squeeze(-1).detach().double()
    return (eta + torch.logit(torch.rand_like(eta).clamp(1e-6, 1 - 1e-6))).unsqueeze(1)

qopt.fit_charts({0: latent_sample(X)})                    # initial chart of module 0
for x, y in loader:
    loss = nll(net(x).squeeze(-1), cuts.knots[0], y)      # cumulative-logit likelihood
    opt.zero_grad(); qopt.zero_grad()
    loss.backward()
    cuts.last_input = latent_sample(x)                    # the chart follows the data
    opt.step(); qopt.step()
```

For a KAN, pass the knot layers, `BinMass(model.knot_layers(), lr=1e-2)`, fit the charts on a sample of the inputs
of every layer and call `model.set_record(True)`, so that every layer keeps its latest inputs. The command
`python -m binmass.train --task feyn:I.6.20 --knots quantile --knot_lr 1e-2` does all of this.

### Tests

```bash
python -m pytest tests -q
```

The 10 tests run in a few seconds on a CPU. They check that

- the closed-form mass gradient $`\gamma=I(m)H`$ equals the autograd gradient in mass coordinates;
- the thresholds stay strictly ordered after steps of size 50;
- one step of size $`\eta`$ changes every mass by a factor in $`[e^{-2\eta},e^{2\eta}]`$ (first Adam step);
- BinMass commutes with an increasing affine change of variable when the chart is transported;
- the Fisher condition number in mass coordinates obeys
  $`\kappa\le\min\{\frac{1-m_{\min}}{1-m_{\max}},2(1-m_{\min})\}\lt 2`$, and in raw coordinates it equals
  $`\cot^2\frac{\pi}{2K+2}`$ at equal masses for every law;
- the chart round-trips, its density matches finite differences, the initial knot levels increase and the
  B-splines form a partition of unity.

## Reproducing the Paper

```bash
python experiments/prepare_data.py          # OpenML data sets -> data/tabular/
bash scripts/reproduce_ordinal.sh           # 91 + 35 runs, CPU
GPUS=0,1 bash scripts/reproduce_kan.sh      # 561 + 357 runs on GPUs 0 and 1
bash scripts/reproduce_controlled.sh        # controlled problems, a few CPU minutes
python experiments/summarize.py             # every result table, recomputed from results/
```

Every run is one line of a job list in [`experiments/jobs/`](experiments/jobs), a command of the form
`python -m binmass.<train|ordinal> <arguments> --out results/<grid>/<task>/<run>.json`.
[`experiments/run_jobs.py`](experiments/run_jobs.py) runs a list in parallel from the repository root and skips every
run whose record exists, so an interrupted grid resumes where it stopped. Without `GPUS`, the KAN runs use `WORKERS`
CPU processes (6 by default).

| Experiment | Job list | Runs | Grid |
| :-- | :-- | --: | :-- |
| Ordinal regression | `ordinal_final.txt` | 91 | 13 (data set, classes) pairs × 4 methods × step sizes |
| Number of classes | `ordinal_classes.txt` | 35 | Kin8nm with 10, 20, 100, 500 and 1000 classes |
| KAN regression | `kan_final.txt` | 561 | 51 tasks × 6 methods × step sizes |
| KAN ablations | `kan_ablation*.txt` | 357 | table size, chart weight, natural gradient, initialization |
| Controlled problems | `reproduce_controlled.sh` | – | condition numbers, seven laws, a far threshold |

- **Records.** [`results/`](results) holds the JSON record of each of the 1,044 runs: its arguments, its learning
  curves, the best epoch, the final thresholds and diagnostics such as knot crossings and empty intervals.
  `experiments/summarize.py` applies the selection rule of the paper (validation step size, validation epoch) to these
  records.
- **Data.** The OpenML data sets are downloaded by `experiments/prepare_data.py` and are not tracked (see
  [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md)). The Feynman equations, the special functions and the
  synthetic functions are generated by the package.

## Repository Structure

```text
.
├── src/binmass/
│   ├── quantile.py        # QuantileChart: tabulated charts, masses, densities, quantile function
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

## Citation

If you find BinMass useful in your research, please cite:

```bibtex
@misc{binmass2027,
  title  = {{BinMass}: Optimizing Ordered Thresholds through the Histogram of the Data},
  author = {{Anonymous Authors}},
  year   = {2027},
  note   = {Under review at the International Conference on Machine Learning (ICML)}
}
```

## License

This repository is released under the [MIT License](LICENSE).
