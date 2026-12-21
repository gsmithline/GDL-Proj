# Geometric Deep Learning for Mechanism Design

Does building **action-relabeling symmetry** into a neural network help it learn
better mechanisms — more sample-efficiently, and with better generalization
outside the training distribution?

This is the implementation of the project proposal (Gabe Smithline, Nov 2026).
It runs on a laptop CPU in minutes; there is no GPU path and nothing to download.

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
solved by damped fixed-point iteration *unrolled inside the autograd graph*
(`gdl/behavior.py`). Welfare is therefore a differentiable function of the
mechanism, and models train by maximizing it directly. No supervised targets, no
need to precompute optimal mechanisms.

**The logit equilibrium is selection-free.** Nash would force an arbitrary
equilibrium choice in multi-equilibrium games, and any ordering-based tie-break
silently breaks permutation equivariance — which would corrupt the exact metric
this project is trying to measure. The logit equilibrium is unique at moderate
`λ` and equivariant by construction.

## The three architectures

All three share the same base MLP and have **identical parameter counts**, so any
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
(`runs/20261201-103538`). Robustness: 3 seeds (`runs/robustness-20261201-104930`).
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
the last two columns rather than the first: **augmentation improves welfare
without conferring the symmetry.** It closes about half the welfare gap while
leaving symmetry error at `1.03e-01` — the same order of magnitude as the plain
MLP's `1.56e-01`, and seven orders from the constrained model. Knowing a
symmetry and obeying one are different things.

### 2. Sample efficiency

```
model                n=64           n=128           n=256           n=512
MLP        +0.316 ± 0.030  +0.357 ± 0.097  +0.499 ± 0.019  +0.558 ± 0.033
MLP + aug  +0.609 ± 0.166  +0.651 ± 0.006  +0.720 ± 0.068  +0.709 ± 0.017
Equivariant +0.617 ± 0.054 +0.732 ± 0.103  +0.770 ± 0.137  +0.854 ± 0.057
```

The equivariant model trained on **64** games beats the plain MLP trained on
**512** — roughly an 8× data multiplier. Honestly though: against *augmentation*
it is not separable at `n=64` (`0.617 ± 0.054` vs `0.609 ± 0.166`) or at `n=256`.
Clean separation appears at `n=128` and `n=512`.

### 3. Generalization

```
model                  normal         uniform   common_interest
MLP            +0.520 ± 0.039  +0.517 ± 0.030    +0.452 ± 0.021
MLP + aug      +0.684 ± 0.018  +0.667 ± 0.033    +0.620 ± 0.031
Equivariant    +0.868 ± 0.020  +0.862 ± 0.023    +0.800 ± 0.026
```

All three stay positive under shift and degrade modestly. Relative drop from
`normal` to `common_interest`: −13% (MLP), −9% (aug), −8% (equivariant). The
ordering is preserved but the effect is small — this is the weakest of the four
results and should not be oversold.

### 4. Behavioral misspecification

Mechanism frozen after training at `λ=2`, then scored against other
rationalities, with the enumerated baseline recomputed at each `λ`.

```
model          lam=0.5      lam=1      lam=2      lam=4      lam=8
MLP             +0.825     +0.717     +0.571     +0.474     +0.431
MLP + aug       +0.902     +0.854     +0.715     +0.612     +0.576
Equivariant     +0.830     +0.905     +0.873     +0.795     +0.751
```

No model collapses; all degrade gracefully as agents become more rational. The
equivariant model degrades least (−14% from `λ=2` to `λ=8`, against −25% for the
plain MLP).

**But the advantage inverts at low rationality.** At `λ=0.5` the equivariant
model (`0.830`) is beaten by augmentation (`0.902`) and merely ties the plain MLP
(`0.825`). When agents barely respond to incentives the welfare landscape is
nearly flat, and the symmetry constraint stops paying for itself. The equivariant
advantage holds at and above the training rationality, not universally.

### 5. Group truncation

`A=4`, where the full group has 576 elements:

```
averaging over       |G|  subgrp   norm. score   err vs full G   err vs subgrp
MLP                    -       -        +0.361        1.56e-01        1.55e-01
strided subset        16   False        +0.543        9.05e-02        8.69e-02
strided subset       144   False        +0.733        6.41e-02        5.34e-02
full group           576    True        +0.722        8.44e-09        8.14e-09
cyclic subgroup       16    True        +0.640        7.24e-02        8.90e-09
```

**Welfare and the symmetry guarantee are decoupled.** A 144-element strided
sample matches the full 576 group on welfare (`0.733 ± 0.065` vs
`0.722 ± 0.102`) while remaining *seven orders* from equivariant. If you only
want performance, cheap approximate averaging gets you there. If you want to
certify that the mechanism treats relabeled actions identically, you must pay for
closure under composition — coverage is not the same thing.

At equal cost the subgroup still wins on both axes: the cyclic subgroup (16
elements) beats the strided sample of the same size on welfare (`0.640` vs
`0.543`) *and* is exactly equivariant with respect to its own elements.

### A note on the metric

`normalized_score` aggregates as a **ratio of means**, not a mean of per-game
ratios. Individual games can have almost no welfare headroom; dividing per game
and then averaging lets one such game dominate. At `λ=8` the minimum per-game
headroom is `~5e-07`, which drove the per-game average to `-257` while the ratio
of means was an ordinary `+0.64`. Two regression tests pin this.

### What was measured versus what was claimed along the way

Three intermediate claims made during development did not survive more seeds or
the metric fix, and are recorded here so they do not resurface:

- *Unconstrained models go negative under distribution shift.* An artifact of a
  single-seed, 30-epoch run. They stay positive (§3).
- *The plain MLP collapses to −1.6 under misspecification.* The metric bug
  above, not a behavioral effect. It degrades smoothly (§4).
- *The equivariant model is ~12× more stable across seeds.* A 3-seed standard
  deviation is too noisy to support this; re-running the same configuration gave
  `±0.004` and `±0.036`. At 5 seeds the spreads are comparable (`±0.037` vs
  `±0.046`).

The *orderings* were stable throughout. The magnitudes and the dramatic effects
were not.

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

### `tests/test_symmetry.py` is the load-bearing file

The most dangerous failure mode in a project like this is a silently
**asymmetric evaluation harness**. If the behavioral model or welfare objective
is not invariant to action relabeling, the symmetry-consistency metric measures
the harness rather than the model, and the equivariant architecture gets credit
it has not earned. The suite asserts invariance of the equilibrium, the welfare
objective, and the enumerated baseline — and also asserts that the plain MLP
*is* measurably non-equivariant, so the comparison cannot become vacuous.

The proposal names this as the most time-consuming part of the project. It is
pinned down by tests rather than by inspection.

## Extending to auctions and voting

The proposal also names multi-item auctions and voting. The seam is deliberate:
anything satisfying this contract drops into `train.py` and `evaluate.py`
unchanged.

- a sampler `(n, ...) -> instances`
- a group action on instances and on mechanism parameters
- a differentiable `social_welfare(instances, params) -> (B,)`
- a set of enumerable candidate mechanisms

For auctions the group becomes bidder × item relabelings and the budget layer is
replaced by an allocation simplex plus payment rule; the equivariance machinery
in `models.py` is reusable as-is.

## Known limitations

- **2 players only.** `N_PLAYERS = 2` is isolated in `gdl/games.py` but the
  einsums in `behavior.py` are written for two.
- **The budget is always spent in full.** A mechanism that would rather not
  intervene neutralizes itself by spreading the budget evenly (a flat subsidy
  cancels in the softmax), so this costs no real expressiveness — but it does
  mean "no intervention" is reached only in the limit.
- **Trained at a single `λ`.** Misspecification is now *measured* (see above)
  but not *mitigated* — no model is trained against a distribution over `λ`,
  which is the obvious fix if the `λ=4` collapse holds up.
- **Payoffs are not normalized** before entering the network. Per-game
  standardization would hand the models some OOD robustness for free; it is left
  out so the generalization numbers stay honest.

## References

1. Rahme, Jelassi, Bruna, Weinberg. *A Permutation-Equivariant Neural Network
   Architecture for Auction Design.* AAAI 35(6):5664–5672, 2021.
2. Liu, Marris, Piliouras, Gemp, Heess. *NfgTransformer: Equivariant
   Representation Learning for Normal-form Games.* ICLR 2024.
