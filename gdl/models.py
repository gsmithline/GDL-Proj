"""The three architectures being compared.

Only two *modules* are needed, because permutation augmentation is a property of
the training loop rather than of the network:

``mlp``         -- plain MLP. No symmetry knowledge at all.
``mlp_aug``     -- the same plain MLP, trained on randomly relabeled games
                   (see ``train.py``). Symmetry is *encouraged* by the data.
``equivariant`` -- the same MLP wrapped in a group-averaging (Reynolds) operator,
                   which makes it *exactly* equivariant by construction.

Why group averaging is exactly equivariant
------------------------------------------
With ``f_eq(U) = (1/|G|) sum_g g^-1 . f(g . U)`` and any ``h`` in ``G``,
substituting ``k = g h`` gives ``f_eq(h . U) = h . f_eq(U)``. This holds for any
base ``f``, so the prior costs no expressiveness within the equivariant class.
The one caveat: it is exact only when averaging over the *whole* group. For
``A >= 4`` the group is truncated (see ``games.all_group_elements``), and the
symmetry-consistency metric will report the resulting error rather than hide it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import games as games_mod
from .mechanism import DEFAULT_BUDGET, project_to_budget

N_PLAYERS = games_mod.N_PLAYERS
MODEL_KINDS = ("mlp", "mlp_aug", "equivariant")


class MLPMechanism(nn.Module):
    """Flatten the payoff tensor, run an MLP, emit one logit per (player, action)."""

    def __init__(self, n_actions: int, hidden: int = 128, depth: int = 2):
        super().__init__()
        self.n_actions = n_actions
        in_dim = N_PLAYERS * n_actions * n_actions
        out_dim = N_PLAYERS * n_actions

        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def logits(self, games: torch.Tensor) -> torch.Tensor:
        b = games.shape[0]
        return self.net(games.reshape(b, -1)).reshape(b, N_PLAYERS, self.n_actions)

    def forward(self, games: torch.Tensor, budget: float = DEFAULT_BUDGET) -> torch.Tensor:
        return project_to_budget(self.logits(games), budget)


class GroupAveraged(nn.Module):
    """Make any base mechanism network exactly equivariant by averaging over ``G``.

    Averaging is done on the *logits*, before the budget layer. Since the budget
    softmax commutes with the group action, averaging there is equivalent and
    keeps the operator linear, which is what the proof above needs.
    """

    def __init__(
        self,
        base: nn.Module,
        n_actions: int,
        max_group: int = 64,
        group_mode: str = "full",
    ):
        super().__init__()
        self.base = base
        self.n_actions = n_actions
        self.group_mode = group_mode

        if group_mode == "cyclic":
            # A genuine subgroup of size A^2: a weaker guarantee that holds.
            group = games_mod.cyclic_subgroup(n_actions)
            self.is_subgroup = True
        elif group_mode == "full":
            # The whole group, or a strided sample of it -- a sample is not a
            # subgroup, so averaging over it guarantees nothing.
            group = games_mod.all_group_elements(n_actions, max_size=max_group)
            self.is_subgroup = len(group) == _full_group_size(n_actions)
        else:
            raise ValueError(f"unknown group_mode {group_mode!r}")
        perms = torch.tensor(group, dtype=torch.long)              # (|G|, 2, A)
        inverse = torch.argsort(perms, dim=-1)                     # (|G|, 2, A)
        self.register_buffer("perms", perms)
        self.register_buffer("inverse", inverse)
        self.exact = len(group) == _full_group_size(n_actions)

    @property
    def group_size(self) -> int:
        return int(self.perms.shape[0])

    def logits(self, games: torch.Tensor) -> torch.Tensor:
        b = games.shape[0]
        n_g = self.group_size

        # Transform the batch by every group element, in one vectorized shot.
        moved = games_mod.act_on_games_batched(games, self.perms)      # (|G|, B, 2, A, A)

        # One forward pass over all |G| * B transformed games.
        out = self.base.logits(moved.reshape(n_g * b, N_PLAYERS, self.n_actions, self.n_actions))
        out = out.reshape(n_g, b, N_PLAYERS, self.n_actions)

        # Undo each transformation, then average over the group.
        return games_mod.act_on_actions_batched(out, self.inverse).mean(dim=0)

    def forward(self, games: torch.Tensor, budget: float = DEFAULT_BUDGET) -> torch.Tensor:
        return project_to_budget(self.logits(games), budget)


def _full_group_size(n_actions: int) -> int:
    import math

    return math.factorial(n_actions) ** 2


def build_model(
    kind: str,
    n_actions: int,
    hidden: int = 128,
    depth: int = 2,
    max_group: int = 64,
    group_mode: str = "full",
) -> tuple[nn.Module, bool]:
    """Return ``(module, use_augmentation)`` for one of :data:`MODEL_KINDS`.

    All three share the same base MLP width/depth so the comparison is about the
    symmetry prior and not about capacity. Note that ``equivariant`` therefore
    has exactly the same parameter count as ``mlp``.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}")

    base = MLPMechanism(n_actions, hidden=hidden, depth=depth)
    if kind == "mlp":
        return base, False
    if kind == "mlp_aug":
        return base, True
    return GroupAveraged(base, n_actions, max_group=max_group, group_mode=group_mode), False
