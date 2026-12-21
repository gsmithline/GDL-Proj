#!/usr/bin/env python3
"""Two experiments that can invalidate the main result, so they run early.

    python scripts/run_robustness.py --quick       # ~2 min sanity check
    python scripts/run_robustness.py               # the real thing

**A. Behavioral misspecification.** Every number in the main comparison is
conditional on agents having rationality ``lam = 2``. A designer rarely knows the
true rationality, so we train at ``lam = 2`` and score the *fixed* learned
mechanism against agents at other ``lam``. The enumerated baseline is recomputed
at each ``lam``, so the model gets no credit for the baseline degrading too.

**B. Group truncation.** At ``A = 3`` the group has ``(3!)^2 = 36`` elements and
averaging is exact. At ``A = 4`` it has 576. If a cheap strided subset were good
enough, the method would scale to auctions; if not, exactness has to be bought.
This sweeps the averaging budget and reports score *and* symmetry error, because
a model can score well while being measurably non-equivariant.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from gdl.evaluate import evaluate_quality, lambda_robustness, symmetry_consistency
from gdl.games import cyclic_subgroup, sample_games
from gdl.models import MODEL_KINDS
from gdl.train import TrainConfig, train

LABELS = {"mlp": "MLP", "mlp_aug": "MLP + aug", "equivariant": "Equivariant"}


def mean_std(v: list[float]) -> tuple[float, float]:
    if not v:
        return float("nan"), float("nan")
    return (v[0], 0.0) if len(v) == 1 else (statistics.mean(v), statistics.stdev(v))


def fmt(v: list[float], places: int = 3) -> str:
    m, s = mean_std(v)
    return f"{m:+.{places}f} ± {s:.{places}f}"


def rule(title: str, width: int = 86) -> None:
    print(f"\n{title}\n" + "-" * width)


# --------------------------------------------------------------------------- #
# A. Behavioral misspecification
# --------------------------------------------------------------------------- #
def lambda_experiment(args) -> dict:
    rule(f"A. BEHAVIORAL MISSPECIFICATION  (trained at lambda=2.0, A={args.n_actions})")
    lambdas = tuple(args.lambdas)
    print(f"{'model':<14}" + "".join(f"{f'lam={l:g}':>17}" for l in lambdas))

    out: dict[str, dict] = {}
    for kind in MODEL_KINDS:
        per_lam: dict[float, list[float]] = {l: [] for l in lambdas}
        for seed in range(args.seeds):
            cfg = TrainConfig(
                n_actions=args.n_actions, n_train=args.n_train, n_val=args.n_val,
                epochs=args.epochs, seed=seed, log_every=10**9,
            )
            res = train(kind, cfg, verbose=False)
            scored = lambda_robustness(res.model, res.val_games, lambdas=lambdas)
            for l in lambdas:
                per_lam[l].append(scored[l]["normalized_score"])

        out[kind] = {str(l): mean_std(per_lam[l]) for l in lambdas}
        print(f"{LABELS[kind]:<14}" + "".join(f"{fmt(per_lam[l]):>17}" for l in lambdas))

    print(f"\n  normalized score, mean +/- std over {args.seeds} seed(s). The mechanism is")
    print("  frozen; only the agents' rationality changes. Baseline recomputed per lambda.")
    return out


# --------------------------------------------------------------------------- #
# B. Group truncation
# --------------------------------------------------------------------------- #
def group_experiment(args) -> dict:
    a = args.group_n_actions
    full = _full_group(a)
    budgets = [b for b in args.group_sizes if b <= full] + [full]
    budgets = sorted(set(budgets))

    rule(f"B. GROUP TRUNCATION  (A={a}, full group = {full} elements)")
    print(
        f"{'averaging over':<22}{'|G|':>6}{'subgrp':>8}{'norm. score':>18}"
        f"{'err vs full G':>16}{'err vs subgrp':>16}"
    )

    subgroup = cyclic_subgroup(a)
    out: dict[str, dict] = {}

    def row(label, scores, syms, sub_syms, used, is_sub):
        print(
            f"{label:<22}{used:>6}{str(is_sub):>8}{fmt(scores):>18}"
            f"{mean_std(syms)[0]:>16.2e}{mean_std(sub_syms)[0]:>16.2e}"
        )

    # References that use no group averaging at all.
    for kind in ("mlp", "mlp_aug"):
        scores, syms, sub_syms = _train_eval(kind, a, args, max_group=1, subgroup=subgroup)
        out[kind] = {
            "scores": mean_std(scores),
            "symmetry_full": mean_std(syms),
            "symmetry_subgroup": mean_std(sub_syms),
        }
        row(LABELS[kind], scores, syms, sub_syms, "-", "-")

    # Strided samples of the group: cheap, but not subgroups.
    for mg in budgets:
        scores, syms, sub_syms, used, is_sub = _train_eval(
            "equivariant", a, args, max_group=mg, subgroup=subgroup, want_meta=True
        )
        key = "full group" if is_sub else f"strided subset"
        out[f"equivariant_strided_{used}"] = {
            "group_size": used, "is_subgroup": is_sub,
            "scores": mean_std(scores),
            "symmetry_full": mean_std(syms),
            "symmetry_subgroup": mean_std(sub_syms),
        }
        row(key, scores, syms, sub_syms, used, is_sub)

    # A genuine subgroup at the same cost as a small strided sample.
    scores, syms, sub_syms, used, is_sub = _train_eval(
        "equivariant", a, args, max_group=0, subgroup=subgroup,
        group_mode="cyclic", want_meta=True,
    )
    out["equivariant_cyclic_subgroup"] = {
        "group_size": used, "is_subgroup": True,
        "scores": mean_std(scores),
        "symmetry_full": mean_std(syms),
        "symmetry_subgroup": mean_std(sub_syms),
    }
    row("cyclic subgroup", scores, syms, sub_syms, used, True)

    print("\n  A strided subset is a *sample* of the group, not a subgroup, so averaging")
    print("  over it guarantees nothing -- its error is as bad against the subgroup as")
    print("  against the full group. The cyclic subgroup costs the same as a 16-element")
    print("  sample but is exactly equivariant w.r.t. its own elements. Only the full")
    print("  group is exact everywhere.")
    return out


def _full_group(n_actions: int) -> int:
    import math

    return math.factorial(n_actions) ** 2


def _train_eval(
    kind: str,
    n_actions: int,
    args,
    max_group: int,
    subgroup: list | None = None,
    group_mode: str = "full",
    want_meta: bool = False,
):
    """Train ``kind`` over every seed; return scores and both symmetry errors.

    Symmetry is measured twice: against random elements of the *full* group, and
    against the cyclic subgroup only. The gap is what distinguishes a genuine
    subgroup from a mere sample of one.
    """
    scores, syms, sub_syms = [], [], []
    used, is_sub = max_group, None
    for seed in range(args.seeds):
        cfg = TrainConfig(
            n_actions=n_actions, n_train=args.n_train, n_val=args.n_val,
            epochs=args.epochs, seed=seed, max_group=max(1, max_group),
            group_mode=group_mode, log_every=10**9,
        )
        res = train(kind, cfg, verbose=False)
        scores.append(evaluate_quality(res.model, res.val_games)["normalized_score"])
        syms.append(
            symmetry_consistency(res.model, res.val_games, n_samples=args.sym_samples)[
                "symmetry_error_mean"
            ]
        )
        sub_syms.append(
            symmetry_consistency(
                res.model, res.val_games, n_samples=args.sym_samples, elements=subgroup
            )["symmetry_error_mean"]
        )
        if hasattr(res.model, "group_size"):
            used, is_sub = res.model.group_size, bool(res.model.is_subgroup)
    return (scores, syms, sub_syms, used, is_sub) if want_meta else (scores, syms, sub_syms)


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--n-actions", type=int, default=3, help="for experiment A")
    p.add_argument("--group-n-actions", type=int, default=4, help="for experiment B")
    p.add_argument("--n-train", type=int, default=512)
    p.add_argument("--n-val", type=int, default=256)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0, 8.0])
    p.add_argument("--group-sizes", type=int, nargs="+", default=[1, 4, 16, 64, 144])
    p.add_argument("--sym-samples", type=int, default=32)
    p.add_argument("--only", choices=["lambda", "group"], help="run just one experiment")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=str, default="runs")

    args = p.parse_args()
    if args.quick:
        args.epochs, args.seeds = 30, 1
        args.n_train, args.n_val = 256, 128
        args.lambdas = [1.0, 2.0, 4.0]
        args.group_sizes = [1, 16]
        args.sym_samples = 8
    return args


def main() -> None:
    args = parse_args()
    started = time.time()

    print("=" * 86)
    print("ROBUSTNESS: BEHAVIORAL MISSPECIFICATION AND GROUP TRUNCATION")
    print(f"{args.seeds} seed(s) | {args.epochs} epochs | n_train={args.n_train}")
    print("=" * 86)

    payload: dict = {"config": vars(args)}
    if args.only != "group":
        payload["lambda_robustness"] = lambda_experiment(args)
    if args.only != "lambda":
        payload["group_truncation"] = group_experiment(args)

    elapsed = time.time() - started
    out_dir = pathlib.Path(args.out) / time.strftime("robustness-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload["elapsed_seconds"] = round(elapsed, 1)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, default=str))

    print(f"\n{'=' * 86}")
    print(f"done in {elapsed:.1f}s -> {out_dir / 'results.json'}")
    print("=" * 86)


if __name__ == "__main__":
    main()
