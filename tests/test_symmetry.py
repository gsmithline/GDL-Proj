"""Symmetry is the whole claim of this project, so it gets asserted, not assumed.

The most dangerous failure mode here is a silently asymmetric *evaluation*: if
the behavioral model or welfare objective is not invariant to action relabeling,
then the symmetry-consistency metric measures the harness rather than the model,
and the equivariant architecture gets credit (or blame) it has not earned.
"""

from __future__ import annotations

import torch

from gdl import games as G
from gdl import behavior, mechanism
from gdl.baselines import best_candidate_welfare, candidate_subsidies
from gdl.models import MODEL_KINDS, build_model

N_ACTIONS = 3
TOL = 1e-4


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- #
# Group action
# --------------------------------------------------------------------------- #
def test_group_action_round_trips():
    gen = _gen()
    u = G.sample_games(8, N_ACTIONS, generator=gen)
    s = torch.randn(8, 2, N_ACTIONS, generator=gen)
    p = G.random_group_element(N_ACTIONS, gen)

    assert torch.allclose(G.act_on_games(G.act_on_games(u, p), G.invert(p)), u)
    assert torch.allclose(G.act_on_actions(G.act_on_actions(s, p), G.invert(p)), s)


def test_full_group_enumerated_for_small_games():
    assert len(G.all_group_elements(2)) == 4      # (2!)^2
    assert len(G.all_group_elements(3)) == 36     # (3!)^2
    assert len(G.all_group_elements(4, max_size=64)) == 64  # truncated, not 576


# --------------------------------------------------------------------------- #
# The evaluation harness must respect the symmetry
# --------------------------------------------------------------------------- #
def test_welfare_is_invariant_under_relabeling():
    """Relabeling a game and its subsidy together must not change welfare."""
    gen = _gen(1)
    u = G.sample_games(32, N_ACTIONS, generator=gen)
    s = mechanism.project_to_budget(torch.randn(32, 2, N_ACTIONS, generator=gen))
    base = mechanism.social_welfare(u, s)

    for _ in range(10):
        p = G.random_group_element(N_ACTIONS, gen)
        moved = mechanism.social_welfare(G.act_on_games(u, p), G.act_on_actions(s, p))
        assert torch.allclose(moved, base, atol=TOL)


def test_equilibrium_is_equivariant_under_relabeling():
    gen = _gen(2)
    u = G.sample_games(16, N_ACTIONS, generator=gen)
    pi0, pi1 = behavior.logit_equilibrium(u)

    for _ in range(5):
        p = G.random_group_element(N_ACTIONS, gen)
        m0, m1 = behavior.logit_equilibrium(G.act_on_games(u, p))
        stacked = torch.stack([pi0, pi1], dim=1)
        expected = G.act_on_actions(stacked, p)
        assert torch.allclose(m0, expected[:, 0], atol=TOL)
        assert torch.allclose(m1, expected[:, 1], atol=TOL)


def test_best_enumerated_candidate_is_invariant():
    """The baseline must not be easier or harder on relabeled games."""
    gen = _gen(3)
    u = G.sample_games(16, N_ACTIONS, generator=gen)
    cands = candidate_subsidies(N_ACTIONS)
    base, _ = best_candidate_welfare(u, cands)

    for _ in range(5):
        p = G.random_group_element(N_ACTIONS, gen)
        moved, _ = best_candidate_welfare(G.act_on_games(u, p), cands)
        assert torch.allclose(moved, base, atol=TOL)


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def test_group_averaged_model_is_exactly_equivariant():
    gen = _gen(4)
    u = G.sample_games(16, N_ACTIONS, generator=gen)
    model, augment = build_model("equivariant", N_ACTIONS)
    model.eval()
    assert not augment
    assert model.exact, "A=3 should use the full group"

    with torch.no_grad():
        base = model(u)
        for _ in range(10):
            p = G.random_group_element(N_ACTIONS, gen)
            lhs = model(G.act_on_games(u, p))
            rhs = G.act_on_actions(base, p)
            assert (lhs - rhs).abs().max() < 1e-5


def test_plain_mlp_is_not_equivariant():
    """Guards against a trivially-equivariant bug making the comparison vacuous."""
    gen = _gen(5)
    u = G.sample_games(32, N_ACTIONS, generator=gen)
    model, _ = build_model("mlp", N_ACTIONS)
    model.eval()

    with torch.no_grad():
        base = model(u)
        worst = max(
            float((model(G.act_on_games(u, p)) - G.act_on_actions(base, p)).abs().max())
            for p in (G.random_group_element(N_ACTIONS, gen) for _ in range(10))
        )
    assert worst > 1e-3, "untrained MLP should visibly violate equivariance"


# --------------------------------------------------------------------------- #
# Feasibility
# --------------------------------------------------------------------------- #
def test_all_models_emit_feasible_mechanisms():
    gen = _gen(6)
    u = G.sample_games(8, N_ACTIONS, generator=gen)
    budget = 2.5
    for kind in MODEL_KINDS:
        model, _ = build_model(kind, N_ACTIONS)
        model.eval()
        with torch.no_grad():
            s = model(u, budget)
        assert (s >= 0).all(), f"{kind} produced a negative subsidy"
        assert torch.allclose(s.sum(dim=(1, 2)), torch.full((8,), budget), atol=1e-4), kind


def test_candidates_are_feasible():
    cands = candidate_subsidies(N_ACTIONS, budget=1.0)
    assert (cands >= 0).all()
    assert torch.allclose(cands.sum(dim=(1, 2)), torch.ones(cands.shape[0]), atol=1e-6)


def test_architectures_have_matched_capacity():
    """Any welfare difference must come from the prior, not from parameter count."""
    counts = {
        k: sum(p.numel() for p in build_model(k, N_ACTIONS)[0].parameters()) for k in MODEL_KINDS
    }
    assert len(set(counts.values())) == 1, counts


# --------------------------------------------------------------------------- #
# Objective sanity
# --------------------------------------------------------------------------- #
def test_flat_subsidy_does_not_change_behavior():
    """A constant added to all of a player's actions cancels in the softmax."""
    gen = _gen(7)
    u = G.sample_games(16, N_ACTIONS, generator=gen)
    flat = torch.full((16, 2, N_ACTIONS), 0.7)
    assert torch.allclose(
        mechanism.social_welfare(u, flat), mechanism.no_intervention_welfare(u), atol=TOL
    )


def test_best_enumerated_beats_doing_nothing():
    gen = _gen(8)
    u = G.sample_games(64, N_ACTIONS, generator=gen)
    best, _ = best_candidate_welfare(u, candidate_subsidies(N_ACTIONS))
    none = mechanism.no_intervention_welfare(u)
    assert (best >= none - TOL).all()
    assert (best - none).mean() > 0.05, "no headroom means the task is degenerate"


def test_welfare_is_differentiable_wrt_subsidy():
    gen = _gen(9)
    u = G.sample_games(8, N_ACTIONS, generator=gen)
    raw = torch.randn(8, 2, N_ACTIONS, generator=gen, requires_grad=True)
    mechanism.social_welfare(u, mechanism.project_to_budget(raw)).sum().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum() > 0


def test_zero_sum_games_have_no_welfare_headroom():
    """In a strictly competitive game welfare is identically zero -- a hard case."""
    gen = _gen(10)
    u = G.sample_games(16, N_ACTIONS, "zero_sum", gen)
    s = mechanism.project_to_budget(torch.randn(16, 2, N_ACTIONS, generator=gen))
    assert mechanism.social_welfare(u, s).abs().max() < TOL


# --------------------------------------------------------------------------- #
# Batched group action (the optimization that makes A=4 feasible)
# --------------------------------------------------------------------------- #
def test_batched_group_action_matches_loop():
    """The vectorized action must be bit-identical to the readable loop version."""
    gen = _gen(11)
    for n_actions in (2, 3, 4):
        u = G.sample_games(5, n_actions, generator=gen)
        perms = torch.tensor(G.all_group_elements(n_actions, max_size=10**9), dtype=torch.long)

        loop = torch.stack(
            [G.act_on_games(u, (perms[k, 0], perms[k, 1])) for k in range(perms.shape[0])]
        )
        assert torch.equal(loop, G.act_on_games_batched(u, perms))

        x = torch.randn(perms.shape[0], 5, 2, n_actions, generator=gen)
        loop_a = torch.stack(
            [G.act_on_actions(x[k], (perms[k, 0], perms[k, 1])) for k in range(perms.shape[0])]
        )
        assert torch.equal(loop_a, G.act_on_actions_batched(x, perms))


# --------------------------------------------------------------------------- #
# Subgroup vs. mere sample
# --------------------------------------------------------------------------- #
def _compose(p, q):
    """Composition under the gather convention used throughout."""
    return tuple(q[i] for i in p)


def test_cyclic_subgroup_is_actually_a_subgroup():
    for n_actions in (3, 4):
        sub = G.cyclic_subgroup(n_actions)
        assert len(sub) == n_actions**2
        members = set(sub)
        identity = (tuple(range(n_actions)), tuple(range(n_actions)))
        assert identity in members
        # Closed under composition -- this is what buys the exactness guarantee.
        for a in sub:
            for b in sub:
                assert (_compose(a[0], b[0]), _compose(a[1], b[1])) in members


def test_strided_subset_is_not_a_subgroup():
    """Guards the claim that strided truncation carries no guarantee."""
    subset = set(G.all_group_elements(4, max_size=16))
    closed = all(
        (_compose(a[0], b[0]), _compose(a[1], b[1])) in subset for a in subset for b in subset
    )
    assert not closed, "a strided sample should not be closed under composition"


def test_subgroup_averaging_is_exact_within_its_subgroup():
    """Averaging over C_A x C_A is exact w.r.t. that subgroup, not the full group."""
    n_actions = 4
    gen = _gen(12)
    u = G.sample_games(12, n_actions, generator=gen)
    model, _ = build_model("equivariant", n_actions, group_mode="cyclic")
    model.eval()
    assert model.group_size == n_actions**2
    assert model.is_subgroup

    with torch.no_grad():
        base = model(u)
        # Exact against the subgroup's own elements.
        for perm in G.cyclic_subgroup(n_actions):
            p = (torch.tensor(perm[0]), torch.tensor(perm[1]))
            err = (model(G.act_on_games(u, p)) - G.act_on_actions(base, p)).abs().max()
            assert err < 1e-5, f"subgroup element violated: {float(err):.2e}"

        # But NOT exact against the full group -- it is a weaker guarantee.
        worst = max(
            float((model(G.act_on_games(u, p)) - G.act_on_actions(base, p)).abs().max())
            for p in (G.random_group_element(n_actions, gen) for _ in range(20))
        )
    assert worst > 1e-4, "cyclic averaging should not be fully S_A x S_A equivariant"


def test_full_group_averaging_is_exact_at_a4():
    """The expensive arm: 576 elements, exact everywhere."""
    gen = _gen(13)
    u = G.sample_games(8, 4, generator=gen)
    model, _ = build_model("equivariant", 4, max_group=576)
    model.eval()
    assert model.group_size == 576 and model.exact

    with torch.no_grad():
        base = model(u)
        for _ in range(10):
            p = G.random_group_element(4, gen)
            assert (model(G.act_on_games(u, p)) - G.act_on_actions(base, p)).abs().max() < 1e-5


# --------------------------------------------------------------------------- #
# Behavioral misspecification
# --------------------------------------------------------------------------- #
def test_baseline_is_recomputed_per_lambda():
    """The enumerated baseline must move with lambda, or the metric flatters the model."""
    from gdl.baselines import best_candidate_welfare, candidate_subsidies

    gen = _gen(14)
    u = G.sample_games(32, N_ACTIONS, generator=gen)
    cands = candidate_subsidies(N_ACTIONS)
    welfares = [float(best_candidate_welfare(u, cands, lam=lam)[0].mean()) for lam in (1.0, 4.0)]
    assert abs(welfares[0] - welfares[1]) > 0.1, "baseline is insensitive to lambda"


def test_lambda_robustness_covers_requested_lambdas():
    from gdl.evaluate import lambda_robustness

    gen = _gen(15)
    u = G.sample_games(8, N_ACTIONS, generator=gen)
    model, _ = build_model("equivariant", N_ACTIONS)
    out = lambda_robustness(model, u, lambdas=(1.0, 2.0))
    assert set(out) == {1.0, 2.0}
    assert all("normalized_score" in v for v in out.values())


# --------------------------------------------------------------------------- #
# The normalized score must survive games with no welfare headroom
# --------------------------------------------------------------------------- #
def test_score_is_stable_when_some_games_have_no_headroom():
    """A per-game ratio divides by ~0 and explodes; a ratio of means does not.

    At high rationality the minimum per-game headroom approaches zero, which is
    what produced a reported score of -257 before the metric was changed.
    """
    from gdl.evaluate import evaluate_quality

    gen = _gen(16)
    games = G.sample_games(128, N_ACTIONS, generator=gen)
    model, _ = build_model("equivariant", N_ACTIONS)

    for lam in (2.0, 8.0):
        q = evaluate_quality(model, games, lam=lam)
        assert abs(q["normalized_score"]) < 5.0, (
            f"score exploded at lam={lam}: {q['normalized_score']}"
        )
        assert q["headroom_mean"] > 0


def test_high_rationality_drives_min_headroom_to_zero():
    """Documents the degenerate regime the metric has to tolerate."""
    from gdl.baselines import best_candidate_welfare, candidate_subsidies
    from gdl.mechanism import no_intervention_welfare

    gen = _gen(17)
    games = G.sample_games(256, N_ACTIONS, generator=gen)
    cands = candidate_subsidies(N_ACTIONS)

    mins = {}
    for lam in (2.0, 8.0):
        best, _ = best_candidate_welfare(games, cands, lam=lam)
        none = no_intervention_welfare(games, lam=lam)
        mins[lam] = float((best - none).min())

    assert mins[8.0] < mins[2.0] / 100, mins
