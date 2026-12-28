"""
Retrain task 179 (index 178) with the old and corrected forward log-probability.

Training goes through the repo's own environment, policy, reward and on-policy update.
Task 179 only ever visits 8 grids, so the trained policy is evaluated exactly by
dynamic programming over (grid, step) instead of by sampling.

    python scripts/revalidate_task179.py --variant legacy --seed 0 --steps 3000 --out r.json

Variants: legacy (argmin-of-Geometrics sampler scored with Geometric(p_a).pmf(a)),
          geometric (same sampler, exact probability), geometric_paper (same sampler,
          pmf at the sampled step count, Algorithm 1), categorical, geometric_replay.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Geometric
from arcle.loaders import ARCLoader

import train as T
from config import CONFIG
from gflow.gflownet_target import FORWARD_DISTS, argmin_geometric_log_probs
from gflow.utils import seed_everything
from policy_target import EnhancedMLPForwardPolicy
from replay_buffer import ReplayBuffer

TASK, SUBMIT, EP_LEN = 178, 4, 10
OPTIONS = {"prob_index": TASK, "adaptation": True, "subprob_index": 0}


class CroppedLinear(torch.nn.Module):
    """First layer without the columns whose input is always 0 (outside the 3x3 grid).

    Those columns get zero gradient and never affect the output, so training is
    unchanged; it only avoids ~230M dead parameters.
    """
    def __init__(self, layer, index):
        super().__init__()
        self.index = index
        self.weight = torch.nn.Parameter(layer.weight.detach()[:, index].clone())
        self.bias = torch.nn.Parameter(layer.bias.detach().clone())

    def forward(self, x):
        return F.linear(x[:, self.index], self.weight, self.bias)


class TablePolicy(torch.nn.Module):
    """Evaluates the policy once per update on all 8 grids and looks states up.

    Same function and gradients as calling the policy at every step, in one batch.
    """
    def __init__(self, policy, grids):
        super().__init__()
        self.policy = policy
        self.states = torch.zeros(len(grids), 30, 30)
        for i, g in enumerate(grids):
            self.states[i, :3, :3] = torch.tensor(g.copy(), dtype=torch.float)
        self.row = {s.numpy().tobytes(): i for i, s in enumerate(self.states)}
        self.table = None

    def forward(self, state, mask=None):
        if self.table is None or (torch.is_grad_enabled() and not self.table.requires_grad):
            self.table = self.policy(self.states, None)[0]
        i = self.row[state[0].numpy().tobytes()]
        return self.table[i:i + 1], mask


def legacy_logit_to_pf(model):
    def logit_to_pf(logits, sample=True, action=None):
        dist = Geometric(probs=logits[0].clamp(1e-20, 1 - 1e-6))
        model.ac = dist.sample().argmin()
        return dist.log_prob(model.ac)[model.ac].reshape(1)
    return logit_to_pf


def build(variant, crop=True, hidden=None, lr=0.0001):
    CONFIG["FORWARD_DIST"] = variant if variant in FORWARD_DISTS else "geometric"
    env = T.initialize_env("entire", TASK, ARCLoader())
    args = argparse.Namespace(ep_len=EP_LEN, env_mode="entire")
    model, _, _ = T.initialize_model(env, 5, 1, "cpu", args)
    if hidden:
        model.forward_policy = EnhancedMLPForwardPolicy(
            state_dim=30, hidden_dim=hidden, num_actions=5, batch_size=1, embedding_dim=8, ep_len=EP_LEN)
    if crop:
        policy = model.forward_policy
        d, n = policy.embedding_dim, policy.state_dim
        index = torch.tensor([(r * n + c) * d + k for r in range(3) for c in range(3) for k in range(d)])
        policy.feature_extractor[0] = CroppedLinear(policy.feature_extractor[0], index)
        table = model.forward_policy = TablePolicy(policy, grids_and_moves()[0])
    if variant == "legacy":
        model.logit_to_pf = legacy_logit_to_pf(model)
    # Default learning rate as in initialize_model; fused is the same update, faster on CPU
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=crop)
    if crop:
        optimizer.register_step_post_hook(lambda *_: setattr(table, "table", None))
    return env, model, optimizer, args


def grids_and_moves():
    ops = [lambda g: np.rot90(g, 1), lambda g: np.rot90(g, 3), np.fliplr, np.flipud]
    start = np.array([[2, 2, 1], [1, 5, 1], [5, 2, 2]])
    grids, moves = [start], []
    for g in grids:
        row = []
        for op in ops:
            new = op(g)
            match = [i for i, h in enumerate(grids) if np.array_equal(h, new)]
            if not match:
                grids.append(new)
            row.append(match[0] if match else len(grids) - 1)
        moves.append(row)
    goal = [i for i, g in enumerate(grids) if np.array_equal(g, start.T)][0]
    return grids, np.array(moves), goal


def shortest_solutions(moves, goal, count):
    """The `count` shortest action sequences that reach the goal and submit it."""
    found, frontier = [], [(0, [])]
    while len(found) < count:
        found += [path + [SUBMIT] for g, path in frontier if g == goal]
        frontier = [(moves[g, a], path + [a]) for g, path in frontier for a in range(4)]
    return found[:count]


def policy_tables(model, variant, grids):
    """Actual action probabilities, and the log P_F / log P_B that the loss sees."""
    s = torch.zeros(len(grids), 30, 30)
    for i, g in enumerate(grids):
        s[i, :3, :3] = torch.tensor(g.copy(), dtype=torch.float)
    with torch.no_grad():
        policy = model.forward_policy
        p, _ = getattr(policy, "policy", policy)(s, None)
        pf, pb = p[:, :5], p[:, 5:]
        if variant == "categorical":
            actual = torch.log(pf / pf.sum(-1, keepdim=True))
        else:
            actual = argmin_geometric_log_probs(pf)
        return actual.exp().double().numpy(), torch.log_softmax(pb, -1).double().numpy()


def evaluate(model, variant, grids, moves, goal, n=5000):
    actual, log_pb = policy_tables(model, variant, grids)
    actual = actual / actual.sum(-1, keepdims=True)
    at = np.zeros(len(grids)); at[0] = 1
    submitted = np.zeros(EP_LEN)
    for t in range(EP_LEN):
        submitted[t] = at[goal] * actual[goal, SUBMIT]
        new = np.zeros_like(at)
        for a in range(4):
            np.add.at(new, moves[:, a], at * actual[:, a])
        at = new
    rng = np.random.default_rng(0)
    correct, residual = {}, []
    for _ in range(n):
        g, path, seen, cycles, lf, lb = 0, [], {0}, 0, 0.0, 0.0
        for t in range(EP_LEN):
            a = rng.choice(5, p=actual[g])
            path.append(int(a)); lf += math.log(actual[g, a]); lb += log_pb[g, a]
            if a != SUBMIT:
                g = moves[g, a]
            cycles += g in seen; seen.add(g)
            if a == SUBMIT:
                break
        done = path[-1] == SUBMIT
        env_r = (10 if done else 5) if g == goal else 0
        r = max(env_r * 15 * 0.9 ** len(path) - cycles, 0)
        residual.append((math.log(r) if r > math.exp(-1) else -1) + lb - lf)
        if done and g == goal:
            correct[tuple(path)] = correct.get(tuple(path), 0) + 1
    lengths = np.arange(1, EP_LEN + 1)
    return {
        "submitted_correct": float(submitted.sum()),
        # The repo's metric: final grid is right, submitted or not
        "final_grid_correct": float(submitted.sum() + at[goal]),
        "mean_len_correct": float((lengths * submitted).sum() / max(submitted.sum(), 1e-12)),
        "unique_correct_per_5000": len(correct),
        # Std of log R + log P_B - log P_F with the true P_F; 0 = exactly reward-proportional
        "tb_residual_std": float(np.std(residual)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True,
                        choices=["legacy", *FORWARD_DISTS, "geometric_replay"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hidden", type=int, help="use a small network with this hidden size")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--replay_sampling", choices=["uniform", "prioritized"], default="uniform")
    parser.add_argument("--demos", type=int, default=0, help="preload this many shortest solutions")
    parser.add_argument("--full", action="store_true", help="keep the uncropped first layer")
    parser.add_argument("--trace", action="store_true", help="print each trajectory")
    parser.add_argument("--out")
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    seed_everything(a.seed)
    env, model, optimizer, args = build(a.variant, crop=not a.full, hidden=a.hidden, lr=a.lr)
    grids, moves, goal = grids_and_moves()
    buffer = ReplayBuffer(CONFIG["REPLAY_BUFFER_CAPACITY"])
    CONFIG["REPLAY_SAMPLING"] = a.replay_sampling
    if a.demos:
        T.preload_demos(model, env, buffer, shortest_solutions(moves, goal, a.demos), OPTIONS)
    history, start = [], time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0:
            history.append({"step": step, **evaluate(model, a.variant, grids, moves, goal)})
            print(a.variant, a.seed, history[-1], f"{time.time() - start:.0f}s", flush=True)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump({"variant": a.variant, "seed": a.seed, "history": history}, f)
        state, info = env.reset(options=OPTIONS)
        if a.variant == "geometric_replay":
            with torch.no_grad():
                final, log = model.sample_states(state, info, return_log=True, batch_size=1)
            T.add_to_replay(buffer, final, log)
            if step % 200 == 199:  # same update count as on-policy: one per episode
                for _ in range(200):
                    T.update_off_policy(model, optimizer, None, buffer, 1, args)
        else:
            log = T.update_on_policy(model, optimizer, None, state, info, args)
        if a.trace:
            print([int(x) for x in log.actions], round(float(sum(log.fwd_probs)), 4), flush=True)


if __name__ == "__main__":
    main()
