import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rule_gfn as G
import rules as R


def make_task():
    rng = np.random.default_rng(0)
    grids = [rng.choice([0, 0, 2, 5], size=(4, 5)) for _ in range(2)]
    return G.Task([(g, R.run(np.asarray(g), [("rotate_90", "all"), ("paint_3", "color_2")])) for g in grids])


def test_names_round_trip():
    for op in G.OPS:
        f, c = G.split_op(op)
        assert G.join_op(f, c) == op
    assert G.split_op("tile_1x2")[1] is None and G.split_op("scale_3")[1] is None and G.split_op("rotate_90")[1] is None


def test_rollout_matches_rules_and_rescoring():
    torch.manual_seed(0)
    task = make_task()
    policy = G.Policy(task.start)
    progs, lp, log_r = G.rollout(policy, [task] * 64)
    assert torch.allclose(lp, G.program_log_probs(policy, task, progs), atol=1e-4)
    for prog in progs:
        s, named = task.start, []
        for a in prog:
            named.append(s.named(a))
            nxt, _ = task.step(s, a)
            if nxt is not None:
                for g0, g in zip(task.start.grids, nxt.grids):
                    assert np.array_equal(R.run(g0, named), g)
            s = nxt
    solution = [G.encode("rotate_90", "all"), G.encode("paint_3", "color_2")]
    assert G.rollout(policy, [task], [solution])[2].item() == G.LOG_REWARD_PER_STEP


def test_first_action_probabilities_sum_to_one():
    torch.manual_seed(1)
    task = make_task()
    policy, s = G.Policy(task.start), task.start
    acts = [(f, c, r) for f in range(len(G.FAMILIES)) for c in (range(10) if G.COLORED[f] else [0]) for r in range(len(G.RULES))
            if G.ALLOWED[f, r] and s.rule_mask[r] and (s.color_mask[c] or not G.COLORED[f])]
    assert len(acts) == s.n_actions()
    with torch.no_grad():
        total = sum(policy.act([s] * len(a), a)[1].exp().sum().item() for a in (acts[i:i + 500] for i in range(0, len(acts), 500)))
    assert abs(total - 1) < 1e-3


def test_tb_training_reaches_reward_distribution():
    """With demos of every solution, P(program) becomes equal for all of them."""
    torch.manual_seed(0)
    task = make_task()
    policy = G.Policy(task.start)
    ends = {}
    solutions = []
    for a in [G.encode("rotate_90", "all"), G.encode("paint_3", "color_2"), G.encode("paint_3", "all")]:
        s, _ = task.step(task.start, a)
        if s is None:
            continue
        for op, rule in itertools.product(["paint_3", "rotate_90"], ["color_2", "color_3", "all"]):
            prog = [a, G.encode(op, rule)]
            if s.rule_mask[prog[1][2]] and task.step(s, prog[1])[1] == G.LOG_REWARD_PER_STEP:
                solutions.append(prog)
    assert len(solutions) >= 2
    opt = torch.optim.Adam(policy.parameters(), 2e-3)
    for _ in range(250):
        _, lp, lr = G.rollout(policy, [task] * 16, explore=0.1)
        _, lp2, lr2 = G.rollout(policy, [task] * len(solutions), solutions)
        loss = G.tb_loss(policy, [task] * 16, lp, lr).mean() + G.tb_loss(policy, [task] * len(solutions), lp2, lr2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    p = G.program_log_probs(policy, task, solutions).exp()
    assert p.sum() > 0.5 and p.max() / p.min() < 2, p


def test_direction_features_tell_up_from_down():
    g = np.zeros((6, 6), dtype=int)
    g[2:4, 2:4] = 3
    try:
        G.set_direction(True)
        states = [G.Task([(g, R.run(g, [(op, "foreground")]))]).start for op in ("move_up", "move_down", "ray_left", "ray_right")]
    finally:
        G.set_direction(False)
    tail = [s.state[44:52] for s in states]  # mean direction features
    assert tail[0][0] > 0 == tail[0][1] and tail[1][1] > 0 == tail[1][0]
    assert tail[2][2] > 0 == tail[2][3] and tail[3][3] > 0 == tail[3][2]
    r = G.RULE_ID["foreground"]
    assert states[0].rule[r, 12] > 0 == states[0].rule[r, 13] and states[3].rule[r, 15] > 0 == states[3].rule[r, 14]


def test_generated_tasks_are_solved_by_their_programs():
    import random
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    import make_tasks as M
    rng = random.Random(0)
    grids = [np.random.default_rng(i).choice([0, 0, 0, 2, 5], size=(6, 7)).tolist() for i in range(4)]
    made = [t for n in (1, 2) for _ in range(150) if (t := M.make(grids, n, rng))]
    assert {t["length"] for t in made} == {1, 2}
    for t in made:
        for prog in t["programs"][:5]:
            assert len(prog) == t["length"]
            assert all(np.array_equal(R.run(i, prog), o) for i, o in t["train"])
