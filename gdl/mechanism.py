"""The mechanism family: action-dependent subsidies under a fixed budget.

A mechanism is a non-negative subsidy ``s`` of shape ``(B, 2, A)`` with
``sum(s) == budget`` for every game. It shifts the incentives agents face, but
**welfare is always scored on the original payoffs** -- the subsidy is a cost of
intervention, not a gain. That is what makes the problem non-trivial: a subsidy
can steer agents toward a jointly better action profile, or waste budget and
steer them somewhere worse.
"""

from __future__ import annotations

import torch

from . import behavior

DEFAULT_BUDGET = 1.0


def project_to_budget(logits: torch.Tensor, budget: float = DEFAULT_BUDGET) -> torch.Tensor:
    """Map unconstrained ``(B, 2, A)`` scores to a feasible subsidy.

    A softmax over the flattened ``2A`` entries scaled by ``budget`` gives
    ``s >= 0`` and ``sum(s) == budget`` exactly, is differentiable everywhere,
    and commutes with the action-relabeling group -- so wrapping a model in this
    layer never breaks equivariance.

    The budget is always spent in full. A mechanism that would rather not
    intervene can still neutralize itself by spreading the budget evenly, so
    this costs no real expressiveness.
    """
    b, n_players, n_actions = logits.shape
    flat = torch.softmax(logits.reshape(b, n_players * n_actions), dim=-1)
    return flat.reshape(b, n_players, n_actions) * budget


def social_welfare(
    games: torch.Tensor,
    subsidy: torch.Tensor,
    lam: float = behavior.DEFAULT_LAMBDA,
    n_iter: int = behavior.DEFAULT_ITERS,
    damping: float = behavior.DEFAULT_DAMPING,
) -> torch.Tensor:
    """Expected sum of **original** payoffs under the induced equilibrium.

    Returns a ``(B,)`` tensor. Differentiable in ``subsidy``.
    """
    pi0, pi1 = behavior.logit_equilibrium(
        behavior.modified_payoffs(games, subsidy), lam=lam, n_iter=n_iter, damping=damping
    )
    total = games[:, 0] + games[:, 1]  # (B, A, A) social welfare of each profile
    return torch.einsum("bi,bj,bij->b", pi0, pi1, total)


def no_intervention_welfare(games: torch.Tensor, **kw) -> torch.Tensor:
    """Welfare when the budget is spread evenly, i.e. incentives are unchanged.

    A flat subsidy adds the same constant to every action of a player, which
    cancels inside the softmax. This is the honest "do nothing" reference.
    """
    b, n_players, n_actions, _ = games.shape
    flat = games.new_full((b, n_players, n_actions), 0.0)
    return social_welfare(games, flat, **kw)
