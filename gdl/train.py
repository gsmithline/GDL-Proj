"""Training loop. The objective is welfare itself -- there are no labels.

Because ``mechanism.social_welfare`` backpropagates through the unrolled logit
equilibrium, we can maximize induced welfare directly. ``mlp_aug`` differs from
``mlp`` only in that each minibatch is randomly relabeled before the forward
pass, which teaches the symmetry from data instead of enforcing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import games as games_mod
from .mechanism import DEFAULT_BUDGET, social_welfare
from .models import build_model


@dataclass
class TrainConfig:
    n_actions: int = 3
    n_train: int = 512
    n_val: int = 256
    distribution: str = "normal"
    budget: float = DEFAULT_BUDGET
    epochs: int = 150
    batch_size: int = 64
    lr: float = 3e-3
    hidden: int = 128
    depth: int = 2
    max_group: int = 64
    group_mode: str = "full"
    seed: int = 0
    log_every: int = 25


@dataclass
class TrainResult:
    model: torch.nn.Module
    kind: str
    config: TrainConfig
    history: list[dict] = field(default_factory=list)
    val_games: torch.Tensor | None = None


def train(kind: str, cfg: TrainConfig, verbose: bool = True) -> TrainResult:
    """Train one architecture and return it with its validation set and history."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    train_games = games_mod.sample_games(cfg.n_train, cfg.n_actions, cfg.distribution, gen)
    val_games = games_mod.sample_games(cfg.n_val, cfg.n_actions, cfg.distribution, gen)

    model, augment = build_model(
        kind, cfg.n_actions, hidden=cfg.hidden, depth=cfg.depth,
        max_group=cfg.max_group, group_mode=cfg.group_mode,
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    result = TrainResult(model=model, kind=kind, config=cfg, val_games=val_games)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(cfg.n_train, generator=gen)
        epoch_welfare, n_seen = 0.0, 0

        for lo in range(0, cfg.n_train, cfg.batch_size):
            batch = train_games[order[lo : lo + cfg.batch_size]]
            if augment:
                # One relabeling per minibatch; over many steps this covers G.
                batch = games_mod.act_on_games(batch, games_mod.random_group_element(cfg.n_actions, gen))

            welfare = social_welfare(batch, model(batch, cfg.budget))
            loss = -welfare.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            epoch_welfare += float(welfare.detach().sum())
            n_seen += batch.shape[0]

        if epoch % cfg.log_every == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                val = float(social_welfare(val_games, model(val_games, cfg.budget)).mean())
            entry = {"epoch": epoch, "train_welfare": epoch_welfare / n_seen, "val_welfare": val}
            result.history.append(entry)
            if verbose:
                print(
                    f"    [{kind:12s}] epoch {epoch:4d}  "
                    f"train {entry['train_welfare']:+.4f}  val {val:+.4f}"
                )

    model.eval()
    return result
