#!/usr/bin/env python3
"""Run the full comparison: mlp vs. mlp_aug vs. equivariant.

    python scripts/run_experiment.py --quick     # ~1 min sanity check
    python scripts/run_experiment.py             # ~8 min, the real thing

Reports the four axes from the proposal -- mechanism quality against the best
enumerated candidate, sample efficiency, symmetry consistency, and held-out
distribution generalization -- aggregated as mean +/- std over seeds, and writes
everything to ``runs/<timestamp>/results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from gdl import games as games_mod
from gdl.evaluate import evaluate_ood, evaluate_quality, symmetry_consistency
from gdl.models import MODEL_KINDS
from gdl.train import TrainConfig, train

LABELS = {
    "mlp": "MLP",
    "mlp_aug": "MLP + aug",
    "equivariant": "Equivariant",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def fmt(values: list[float], places: int = 3) -> str:
    m, s = mean_std(values)
    return f"{m:+.{places}f} ± {s:.{places}f}"


def epochs_for_constant_steps(n_train: int, batch_size: int, target_steps: int) -> int:
    """Pick epochs so total gradient steps stay ~constant as ``n_train`` varies.

    Without this, a sample-efficiency sweep confounds dataset size with training
    budget: smaller datasets would get proportionally fewer updates.
    """
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    return max(1, round(target_steps / steps_per_epoch))


def rule(title: str, width: int = 78) -> None:
    print(f"\n{title}\n" + "-" * width)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def main_comparison(args) -> dict:
    """Train every architecture at the full sample size, on several seeds."""
    rule(f"1+3. MECHANISM QUALITY AND SYMMETRY CONSISTENCY  (n_train={args.n_train})")
    print(
        f"{'model':<14}{'norm. score':>18}{'welfare':>18}"
        f"{'symmetry err':>16}{'beats none':>14}"
    )

    results: dict[str, dict] = {}
    trained: dict[str, list[torch.nn.Module]] = {}

    for kind in MODEL_KINDS:
        scores, welfares, sym, beats = [], [], [], []
        for seed in range(args.seeds):
            cfg = TrainConfig(
                n_actions=args.n_actions,
                n_train=args.n_train,
                n_val=args.n_val,
                epochs=args.epochs,
                seed=seed,
                log_every=args.epochs if args.quiet else args.log_every,
            )
            res = train(kind, cfg, verbose=not args.quiet)

            q = evaluate_quality(res.model, res.val_games)
            s = symmetry_consistency(res.model, res.val_games, n_samples=args.sym_samples)

            scores.append(q["normalized_score"])
            welfares.append(q["welfare_model"])
            sym.append(s["symmetry_error_mean"])
            beats.append(q["beats_no_intervention"])

            trained.setdefault(kind, []).append(res.model)
            if seed == 0:
                baseline = q

        results[kind] = {
            "normalized_score": mean_std(scores),
            "welfare_model": mean_std(welfares),
            "symmetry_error_mean": mean_std(sym),
            "beats_no_intervention": mean_std(beats),
            "reference": {
                "welfare_none": baseline["welfare_none"],
                "welfare_best_enumerated": baseline["welfare_best_enumerated"],
            },
        }
        sym_m, _ = mean_std(sym)
        print(
            f"{LABELS[kind]:<14}{fmt(scores):>18}{fmt(welfares):>18}"
            f"{sym_m:>16.2e}{fmt(beats, 2):>14}"
        )

    print(
        f"\n  reference points: doing nothing "
        f"{baseline['welfare_none']:+.3f}  |  best enumerated candidate "
        f"{baseline['welfare_best_enumerated']:+.3f}"
    )
    print("  normalized score: 0 = no better than doing nothing, 1 = matches best enumerated.")
    return results, trained


def sample_efficiency(args) -> dict:
    """Quality vs. training-set size, with gradient steps held constant."""
    rule("2. SAMPLE EFFICIENCY  (gradient steps held constant across sizes)")
    sizes = args.sample_sizes
    header = f"{'model':<14}" + "".join(f"{f'n={n}':>16}" for n in sizes)
    print(header)

    out: dict[str, dict] = {}
    for kind in MODEL_KINDS:
        row, per_size = [], {}
        for n_train in sizes:
            scores = []
            for seed in range(args.sweep_seeds):
                cfg = TrainConfig(
                    n_actions=args.n_actions,
                    n_train=n_train,
                    n_val=args.n_val,
                    epochs=epochs_for_constant_steps(n_train, 64, args.target_steps),
                    seed=seed,
                    log_every=10**9,
                )
                res = train(kind, cfg, verbose=False)
                scores.append(evaluate_quality(res.model, res.val_games)["normalized_score"])
            per_size[n_train] = mean_std(scores)
            row.append(fmt(scores))
        out[kind] = per_size
        print(f"{LABELS[kind]:<14}" + "".join(f"{c:>16}" for c in row))
    return out


def generalization(args, trained: dict[str, list[torch.nn.Module]]) -> dict:
    """Quality on payoff distributions the models never saw, over every seed.

    The held-out games are drawn from a fixed seed, so all models face identical
    instances and the headroom denominator is model-independent.
    """
    rule("4. GENERALIZATION TO HELD-OUT PAYOFF DISTRIBUTIONS  (trained on 'normal')")
    dists = games_mod.DISTRIBUTIONS
    print(f"{'model':<14}" + "".join(f"{d:>20}" for d in dists))

    out: dict[str, dict] = {}
    headroom: dict[str, float] = {}

    for kind, model_list in trained.items():
        scores: dict[str, list[float]] = {d: [] for d in dists}
        for model in model_list:
            ood = evaluate_ood(model, args.n_actions, n_games=args.n_val, distributions=dists)
            for d in dists:
                scores[d].append(ood[d]["normalized_score"])
                headroom[d] = ood[d]["welfare_best_enumerated"] - ood[d]["welfare_none"]

        out[kind] = {d: mean_std(scores[d]) for d in dists}
        cells = [
            "n/a (no headroom)" if headroom[d] < 1e-3 else fmt(scores[d])
            for d in dists
        ]
        print(f"{LABELS[kind]:<14}" + "".join(f"{c:>20}" for c in cells))

    print(f"\n  mean +/- std over {args.seeds} seed(s). 'normal' is in-distribution;")
    print("  the rest are shifts. zero_sum has zero welfare by construction, so no")
    print("  mechanism can help -- reported as n/a.")
    return out


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-actions", type=int, default=3)
    p.add_argument("--n-train", type=int, default=512)
    p.add_argument("--n-val", type=int, default=256)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--seeds", type=int, default=3, help="seeds for the main comparison")
    p.add_argument("--sweep-seeds", type=int, default=2, help="seeds for the sample-efficiency sweep")
    p.add_argument("--sample-sizes", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--target-steps", type=int, default=960, help="gradient steps per sweep run")
    p.add_argument("--sym-samples", type=int, default=32)
    p.add_argument("--log-every", type=int, default=40)
    p.add_argument("--quiet", action="store_true", help="suppress per-epoch logs")
    p.add_argument("--skip-sweep", action="store_true", help="skip the sample-efficiency sweep")
    p.add_argument("--quick", action="store_true", help="tiny settings for a fast sanity check")
    p.add_argument("--out", type=str, default="runs")

    args = p.parse_args()
    if args.quick:
        args.epochs, args.seeds, args.sweep_seeds = 30, 1, 1
        args.n_train, args.n_val = 256, 128
        args.sample_sizes, args.target_steps = [64, 256], 120
        args.sym_samples, args.quiet = 8, True
    return args


def main() -> None:
    args = parse_args()
    started = time.time()

    print("=" * 78)
    print("GEOMETRIC DEEP LEARNING FOR MECHANISM DESIGN")
    print("action-dependent subsidies on 2-player normal-form games")
    print(f"A={args.n_actions} actions | {args.seeds} seed(s) | {args.epochs} epochs")
    print("=" * 78)

    results, trained = main_comparison(args)
    sweep = {} if args.skip_sweep else sample_efficiency(args)
    ood = generalization(args, trained)

    elapsed = time.time() - started
    out_dir = pathlib.Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "quality_and_symmetry": results,
        "sample_efficiency": sweep,
        "generalization": ood,
        "elapsed_seconds": round(elapsed, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, default=str))

    print(f"\n{'=' * 78}")
    print(f"done in {elapsed:.1f}s -> {out_dir / 'results.json'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
