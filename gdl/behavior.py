"""The fixed model of agent behavior: logit (quantal-response) equilibrium.

Agents are boundedly rational with a fixed rationality ``lam``. Given the
*modified* payoffs produced by a mechanism, each player's mixed strategy solves

    pi_i(a)  proportional to  exp(lam * E[payoff_i | a_i = a, pi_{-i}])

We solve this by damped fixed-point iteration from a uniform start, unrolled for
a fixed number of steps *inside the autograd graph*. That makes the resulting
welfare a differentiable function of the mechanism, so a model can be trained by
maximizing welfare directly -- no supervised targets required.

Two properties matter for this project:

1. **Equivariance.** Uniform initialization, softmax, and the contraction are
   all permutation-equivariant, so relabeling actions relabels the equilibrium
   and nothing else. The behavioral model therefore cannot silently break the
   symmetry the architectures are being tested on. ``tests/test_symmetry.py``
   asserts this.
2. **Determinism.** Unlike Nash, the logit equilibrium at moderate ``lam`` is
   unique and selection-free, so there is no arbitrary tie-breaking to confound
   the comparison.
"""

from __future__ import annotations

import torch

DEFAULT_LAMBDA = 2.0
DEFAULT_ITERS = 60
DEFAULT_DAMPING = 0.5


def modified_payoffs(games: torch.Tensor, subsidy: torch.Tensor) -> torch.Tensor:
    """Add an action-dependent subsidy to each player's own payoffs.

    ``games``   -- ``(B, 2, A, A)`` original payoffs.
    ``subsidy`` -- ``(B, 2, A)``, ``subsidy[b, i, a]`` paid to player ``i`` for
    playing action ``a``. Player 0's action indexes axis ``-2``, player 1's
    indexes axis ``-1``.
    """
    s0 = subsidy[:, 0].unsqueeze(-1)  # (B, A, 1) -> varies along player 0's axis
    s1 = subsidy[:, 1].unsqueeze(-2)  # (B, 1, A) -> varies along player 1's axis
    return torch.stack([games[:, 0] + s0, games[:, 1] + s1], dim=1)


def logit_equilibrium(
    payoffs: torch.Tensor,
    lam: float = DEFAULT_LAMBDA,
    n_iter: int = DEFAULT_ITERS,
    damping: float = DEFAULT_DAMPING,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(pi0, pi1)``, each ``(B, A)``, the logit equilibrium of ``payoffs``.

    ``payoffs`` is ``(B, 2, A, A)`` and is taken as given -- pass the *modified*
    payoffs if a mechanism is in play.
    """
    b, _, n_actions, _ = payoffs.shape
    u0, u1 = payoffs[:, 0], payoffs[:, 1]

    pi0 = payoffs.new_full((b, n_actions), 1.0 / n_actions)
    pi1 = payoffs.new_full((b, n_actions), 1.0 / n_actions)

    for _ in range(n_iter):
        # Expected payoff to each of player i's actions against the opponent.
        q0 = torch.einsum("bij,bj->bi", u0, pi1)
        q1 = torch.einsum("bij,bi->bj", u1, pi0)
        pi0 = (1.0 - damping) * pi0 + damping * torch.softmax(lam * q0, dim=-1)
        pi1 = (1.0 - damping) * pi1 + damping * torch.softmax(lam * q1, dim=-1)

    return pi0, pi1


def equilibrium_residual(
    payoffs: torch.Tensor,
    pi0: torch.Tensor,
    pi1: torch.Tensor,
    lam: float = DEFAULT_LAMBDA,
) -> torch.Tensor:
    """Max deviation from the fixed point, per game. A convergence diagnostic."""
    q0 = torch.einsum("bij,bj->bi", payoffs[:, 0], pi1)
    q1 = torch.einsum("bij,bi->bj", payoffs[:, 1], pi0)
    r0 = (torch.softmax(lam * q0, dim=-1) - pi0).abs().amax(dim=-1)
    r1 = (torch.softmax(lam * q1, dim=-1) - pi1).abs().amax(dim=-1)
    return torch.maximum(r0, r1)
