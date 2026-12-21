# Geometric Deep Learning for Mechanism Design

Does building **action-relabeling symmetry** into a neural network help it learn
better mechanisms — more sample-efficiently, and with better generalization
outside the training distribution?


## The setup

| Piece | Choice |
|---|---|
| **Setting** | 2-player normal-form games, `A` actions each. Payoffs `U[i, a0, a1]`. |
| **Mechanism** | Action-dependent subsidies `s[i, a] ≥ 0` with `Σ s = B` (fixed budget). |
| **Agent behavior** | Logit / quantal-response equilibrium at fixed rationality `λ`. |
| **Objective** | Expected social welfare under the **original** payoffs. |
| **Symmetry group** | Per-player action relabelings, `S_A × S_A`. |

The subsidy shifts the incentives agents face, but welfare is always scored on
the original payoffs — intervention is a cost, not a gain. A mechanism has to
actually steer agents toward a jointly better profile to earn anything.

### Two design decisions worth knowing

**Welfare is differentiable, so there are no labels.** The logit equilibrium is
solved by damped fixed-point iteration (`gdl/behavior.py`). Welfare is therefore a differentiable function of the
mechanism, and models train by maximizing it directly. No supervised targets, no need to precompute optimal mechanisms.

**The logit equilibrium is selection-free.** Nash would force an arbitrary
equilibrium choice in multi-equilibrium games, and any ordering-based tie-break
silently breaks permutation equivariance,  which would corrupt the exact metric
this project is trying to measure. Hence we use the logit equilibrium  `λ` and it is equivariant by construction.

## The three architectures

All three share the same base MLP and have identical parameter counts, so any
difference is attributable to the symmetry prior rather than to capacity.

| Kind | Symmetry knowledge |
|---|---|
| `mlp` | None. |
| `mlp_aug` | Encouraged by data — each minibatch is randomly relabeled. |
| `equivariant` | Enforced exactly, by group averaging over `S_A × S_A`. |

Group averaging uses the Reynolds operator `f_eq(U) = (1/|G|) Σ_g g⁻¹·f(g·U)`,
which is exactly equivariant for *any* base `f`: substituting `k = gh` gives
`f_eq(h·U) = h·f_eq(U)`. The prior costs no expressiveness within the
equivariant class.

The group has `(A!)²` elements — 36 for `A=3`, but 576 for `A=4`. Averaging is
vectorized (`games.act_on_games_batched`), so even 576 costs only ~5.5ms per
forward and the exact arm stays affordable. Two cheaper options exist, and they
are **not** equivalent:

| averaging over | cost | guarantee |
|---|---|---|
| full group | `(A!)²` | exact for all of `S_A × S_A` |
| cyclic subgroup `C_A × C_A` | `A²` | **exact for its own elements** |
| strided subset | tunable | **none** — not closed under composition |

This distinction turned out to matter a lot; see below.

## Quick start

```bash
pip install -e ".[dev]"          # or: uv pip install -e ".[dev]"
pytest -q                        # 14 tests, ~1s
python scripts/run_experiment.py --quick    # ~30s sanity check
python scripts/run_experiment.py            # main comparison
python scripts/run_robustness.py            # misspecification + group truncation
```

Results are written to `runs/<timestamp>/results.json`.

## What gets measured

The four axes from the proposal:

1. **Mechanism quality** — welfare against the best enumerated candidate.
2. **Sample efficiency** — quality vs. training-set size, with **gradient steps
   held constant** across sizes. Without that control the sweep would confound
   dataset size with training budget.
3. **Symmetry consistency** — mean/max violation of `f(g·U) = g·f(U)`, reported
   in subsidy units so it reads against the budget.
4. **Generalization** — quality on payoff distributions never trained on.

**Normalized score** is the headline number: the fraction of achievable welfare
gain captured, where `0` = no better than not intervening and `1` = matching the
best enumerated candidate. The baseline picks its ideal candidate *per game with
full hindsight*, which no learned model can do — so matching it is already a good
result, and exceeding it means finding structure outside the candidate set.

## Results

Main comparison: **5 seeds, 120 epochs, `A=3`, `n_train=512`**
(`runs/20261201-103538`). 3 seeds (`runs/robustness-20261201-104930`).
Figures regenerate with `python scripts/make_figures.py`.

### 1. Mechanism quality and symmetry

```
model          norm. score         welfare    symmetry err   beats none
MLP          +0.574 ± 0.046  +1.356 ± 0.039        1.56e-01         0.88
MLP + aug    +0.718 ± 0.024  +1.446 ± 0.074        1.03e-01         0.95
Equivariant  +0.878 ± 0.037  +1.548 ± 0.079        1.36e-08         0.98
```

Reference points: doing nothing `+0.987`, best enumerated candidate `+1.591`.

The ordering is clean with non-overlapping error bars. The sharpest point is in
the last two columns rather than the first: augmentation improves welfare
without conferring the symmetry. It closes about half the welfare gap while
leaving symmetry error at `1.03e-01` the same order of magnitude as the plain
MLP's `1.56e-01`, and seven orders from the constrained model.

### 2. Sample efficiency

```
model                n=64           n=128           n=256           n=512
MLP        +0.316 ± 0.030  +0.357 ± 0.097  +0.499 ± 0.019  +0.558 ± 0.033
MLP + aug  +0.609 ± 0.166  +0.651 ± 0.006  +0.720 ± 0.068  +0.709 ± 0.017
Equivariant +0.617 ± 0.054 +0.732 ± 0.103  +0.770 ± 0.137  +0.854 ± 0.057
```

The equivariant model trained on 64 games beats the plain MLP trained on
512 roughly an 8× data multiplier. Honestly though: against augmentation
it is not separable at `n=64` (`0.617 ± 0.054` vs `0.609 ± 0.166`) or at `n=256`.
Clean separation appears at `n=128` and `n=512`.

### 3. Generalization

```
model                  normal         uniform   common_interest
MLP            +0.520 ± 0.039  +0.517 ± 0.030    +0.452 ± 0.021
MLP + aug      +0.684 ± 0.018  +0.667 ± 0.033    +0.620 ± 0.031
Equivariant    +0.868 ± 0.020  +0.862 ± 0.023    +0.800 ± 0.026
```

All three stay positive under shift and degrade modestly. Relative drop from `normal` to `common_interest`: −13% (MLP), −9% (aug), −8% (equivariant). 

### 4. Behavioral misspecification

Mechanism frozen after training at `λ=2`, then scored against other rationalities, with the enumerated baseline recomputed at each `λ`.

```
model          lam=0.5      lam=1      lam=2      lam=4      lam=8
MLP             +0.825     +0.717     +0.571     +0.474     +0.431
MLP + aug       +0.902     +0.854     +0.715     +0.612     +0.576
Equivariant     +0.830     +0.905     +0.873     +0.795     +0.751
```

No model collapses, all degrade gracefully as agents become more rational. The
equivariant model degrades least (−14% from `λ=2` to `λ=8`, against −25% for the
plain MLP).

At `λ=0.5` the equivariant model (`0.830`) is beaten by augmentation (`0.902`) and merely ties the plain MLP
(`0.825`). When agents barely respond to incentives the welfare landscape is nearly flat, and the symmetry constraint stops paying for itself. The equivariant advantage holds at and above the training rationality, not universally.


## Layout

```
gdl/
  games.py       random game generation + the S_A × S_A group action
  behavior.py    logit equilibrium (differentiable, unrolled)
  mechanism.py   subsidies, budget projection, social welfare
  models.py      the three architectures
  baselines.py   enumerated candidate mechanisms
  train.py       welfare-maximizing training loop
  evaluate.py    the four metrics
scripts/
  run_experiment.py    main comparison: quality, sample efficiency, OOD
  run_robustness.py    misspecification + group truncation
  make_figures.py      publication figures from the results JSON
tests/
  test_symmetry.py     21 tests
figures/               fig1..fig5, PDF (for LaTeX) + PNG
```
