"""The four evaluation axes from the proposal.

1. **Mechanism quality** -- welfare relative to the best enumerated candidate.
2. **Sample efficiency** -- quality as a function of training-set size
   (driven by ``scripts/run_experiment.py``, which calls :func:`evaluate_quality`
   at several ``n_train``).
3. **Symmetry consistency** -- how far the learned mechanism is from equivariant.
4. **Generalization** -- quality on held-out payoff distributions.
"""

from __future__ import annotations

import torch

from . import games as games_mod
from .baselines import best_candidate_welfare, candidate_subsidies
from .behavior import DEFAULT_LAMBDA
from .mechanism import DEFAULT_BUDGET, no_intervention_welfare, social_welfare

EPS = 1e-6


@torch.no_grad()
def evaluate_quality(
    model: torch.nn.Module,
    games: torch.Tensor,
    candidates: torch.Tensor | None = None,
    budget: float = DEFAULT_BUDGET,
    lam: float = DEFAULT_LAMBDA,
) -> dict:
    """Welfare of the learned mechanism against both reference points.

    ``normalized_score`` is the fraction of the achievable gain that the model
    captures: ``0`` means no better than not intervening, ``1`` means it matches
    the best enumerated candidate chosen with hindsight per game, and ``> 1``
    means it found something outside the candidate set.
    """
    n_actions = games.shape[-1]
    if candidates is None:
        candidates = candidate_subsidies(n_actions, budget)

    model.eval()
    # lam is threaded into all three terms: if agents are less rational than the
    # model assumed, the baseline's best candidate changes too, so re-scoring the
    # model against a lam=2 baseline would flatter it.
    w_model = social_welfare(games, model(games, budget), lam=lam)
    w_none = no_intervention_welfare(games, lam=lam)
    w_best, _ = best_candidate_welfare(games, candidates, lam=lam)

    # Aggregate as a RATIO OF MEANS, not a mean of per-game ratios.
    #
    # Individual games can have almost no headroom -- no mechanism helps them --
    # and dividing by that produces an arbitrarily large per-game score that
    # dominates the average. The effect is invisible at moderate rationality and
    # catastrophic at high rationality: at lam=8 the minimum per-game headroom is
    # ~5e-7, which swung the per-game mean to -257 while the ratio of means was a
    # perfectly ordinary +0.64. The ratio of means weights each game by how much
    # welfare was actually available in it, which is the quantity we care about.
    headroom_per_game = w_best - w_none
    denom = float(headroom_per_game.mean())
    score = (float(w_model.mean()) - float(w_none.mean())) / max(denom, EPS)

    # Kept as a diagnostic so the degenerate regime is visible rather than silent.
    per_game = float(((w_model - w_none) / headroom_per_game.clamp_min(EPS)).mean())

    return {
        "welfare_model": float(w_model.mean()),
        "welfare_none": float(w_none.mean()),
        "welfare_best_enumerated": float(w_best.mean()),
        "normalized_score": score,
        "normalized_score_per_game": per_game,
        "headroom_mean": denom,
        "headroom_min": float(headroom_per_game.min()),
        "beats_no_intervention": float((w_model > w_none).float().mean()),
        "matches_best_enumerated": float((w_model >= w_best - 1e-4).float().mean()),
    }


@torch.no_grad()
def symmetry_consistency(
    model: torch.nn.Module,
    games: torch.Tensor,
    n_samples: int = 32,
    budget: float = DEFAULT_BUDGET,
    seed: int = 0,
    elements: list | None = None,
) -> dict:
    """Mean/max violation of ``f(g.U) == g.f(U)`` over random group elements.

    Reported in the same units as the subsidy, so it is readable against the
    budget. An exactly equivariant model scores at float-precision noise.
    """
    n_actions = games.shape[-1]
    gen = torch.Generator().manual_seed(seed)
    model.eval()

    base = model(games, budget)
    mean_errs, max_errs = [], []
    for step in range(n_samples):
        if elements is None:
            p = games_mod.random_group_element(n_actions, gen)
        else:
            # Sample from a restricted set, e.g. only a subgroup's own elements.
            pick = elements[int(torch.randint(len(elements), (1,), generator=gen))]
            p = (torch.tensor(pick[0]), torch.tensor(pick[1]))
        lhs = model(games_mod.act_on_games(games, p), budget)  # f(g . U)
        rhs = games_mod.act_on_actions(base, p)                # g . f(U)
        diff = (lhs - rhs).abs()
        mean_errs.append(float(diff.mean()))
        max_errs.append(float(diff.max()))

    return {
        "symmetry_error_mean": sum(mean_errs) / len(mean_errs),
        "symmetry_error_max": max(max_errs),
        "relative_to_budget": (sum(mean_errs) / len(mean_errs)) / budget,
    }


@torch.no_grad()
def evaluate_ood(
    model: torch.nn.Module,
    n_actions: int,
    n_games: int = 256,
    distributions: tuple[str, ...] = games_mod.DISTRIBUTIONS,
    budget: float = DEFAULT_BUDGET,
    seed: int = 1234,
) -> dict[str, dict]:
    """Quality on each payoff distribution, including ones never trained on."""
    candidates = candidate_subsidies(n_actions, budget)
    out: dict[str, dict] = {}
    for dist in distributions:
        gen = torch.Generator().manual_seed(seed)  # same games across models
        held_out = games_mod.sample_games(n_games, n_actions, dist, gen)
        out[dist] = evaluate_quality(model, held_out, candidates, budget)
    return out


@torch.no_grad()
def lambda_robustness(
    model: torch.nn.Module,
    games: torch.Tensor,
    lambdas: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0),
    budget: float = DEFAULT_BUDGET,
) -> dict[float, dict]:
    """Score a mechanism against agents whose rationality is *not* what it trained on.

    Behavioral misspecification is a live concern in mechanism design: the
    designer rarely knows the true rationality. The mechanism is held fixed while
    ``lam`` varies, and the enumerated baseline is recomputed at each ``lam`` so
    the normalized score stays an honest comparison rather than crediting the
    model for the baseline also degrading.
    """
    n_actions = games.shape[-1]
    candidates = candidate_subsidies(n_actions, budget)
    return {
        lam: evaluate_quality(model, games, candidates, budget, lam=lam) for lam in lambdas
    }
