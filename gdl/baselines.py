"""Enumerated mechanism candidates -- the reference the learned models are scored against.

The proposal asks for "mechanism quality relative to the best enumerated
candidate". We enumerate a fixed, game-independent set of feasible subsidies and
take the best one *per game*. This is a strong baseline: it is allowed to pick
the ideal candidate with full hindsight for every game, which no learned model
can do. A learned model beating it means the model found structure outside the
candidate set; matching it is already a good result.
"""

from __future__ import annotations

import itertools

import torch

from .games import N_PLAYERS
from .mechanism import DEFAULT_BUDGET, social_welfare


def candidate_subsidies(
    n_actions: int, budget: float = DEFAULT_BUDGET, include_pairs: bool = True
) -> torch.Tensor:
    """A fixed set of feasible subsidies, shape ``(K, 2, A)``.

    Contains the simplex vertices (whole budget on one player-action), the
    uniform point (equivalent to no intervention), and optionally every 50/50
    split across two player-actions. For ``A = 3`` that is ``6 + 1 + 15 = 22``.
    """
    slots = [(i, a) for i in range(N_PLAYERS) for a in range(n_actions)]
    out: list[torch.Tensor] = []

    for i, a in slots:  # vertices
        s = torch.zeros(N_PLAYERS, n_actions)
        s[i, a] = budget
        out.append(s)

    out.append(torch.full((N_PLAYERS, n_actions), budget / (N_PLAYERS * n_actions)))

    if include_pairs:
        for (i, a), (j, b) in itertools.combinations(slots, 2):
            s = torch.zeros(N_PLAYERS, n_actions)
            s[i, a] = budget / 2
            s[j, b] += budget / 2
            out.append(s)

    return torch.stack(out)


@torch.no_grad()
def best_candidate_welfare(
    games: torch.Tensor, candidates: torch.Tensor, chunk: int = 4096, **welfare_kw
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best achievable welfare over ``candidates``, per game.

    Returns ``(best_welfare, best_index)``, each of length ``B``. Evaluated in
    chunks so memory stays flat for large ``B * K``.
    """
    b, k = games.shape[0], candidates.shape[0]
    scores = games.new_empty((b, k))

    # Every (game, candidate) pair, streamed.
    pairs_per_chunk = max(1, chunk // k)
    for lo in range(0, b, pairs_per_chunk):
        hi = min(b, lo + pairs_per_chunk)
        sub = games[lo:hi]
        n = hi - lo
        g_rep = sub.repeat_interleave(k, dim=0)                    # (n*k, 2, A, A)
        c_rep = candidates.unsqueeze(0).expand(n, -1, -1, -1).reshape(n * k, *candidates.shape[1:])
        scores[lo:hi] = social_welfare(g_rep, c_rep, **welfare_kw).reshape(n, k)

    best, idx = scores.max(dim=1)
    return best, idx
