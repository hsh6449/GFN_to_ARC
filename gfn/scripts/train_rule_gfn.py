"""
Train the task-conditioned rule GFlowNet on part of the tasks that the exhaustive search
solved, and evaluate it on the held-out rest.

Methods
  gfn       trajectory balance; on-policy samples plus replay of its own successes
  gfn_demo  the same, plus replay of the solutions found by the exhaustive search
  bc        imitation: maximum likelihood on the search solutions (same network)
  bc_self   imitation that also explores: maximum likelihood on the solutions given plus the
            ones its own samples found (same samples and reward checks as gfn_demo)

With --given random or simplest, each training task shows only one of its solutions, and
gfn_demo and bc_self replay it together with the ones they find.

Evaluation is exact, not sampled: P(solve) is the summed probability of all solutions of the
length the search found, so 1/P(solve) is the expected number of trajectories.

    python scripts/train_rule_gfn.py --method gfn_demo --fold 0 --seed 0 --out r.json
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from functools import lru_cache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import torch
from arcle.loaders import ARCLoader

import rule_gfn as G
from rules import _properties, _selections

# Smaller caches than the search uses: about ten runs share the memory of one machine
G.R._selections = lru_cache(maxsize=1500)(_selections.__wrapped__)
G.R._properties = lru_cache(maxsize=1500)(_properties.__wrapped__)


def complexity(program):
    """Description length proxy: table entries, then name length."""
    return sum(op.count(":") for op, _ in program), sum(len(rule) for _, rule in program)


def pick_given(index, programs, how):
    """Positions of the solutions a training task shows. Same for every method and seed."""
    if how == "all":
        return list(range(len(programs)))
    if how == "simplest":
        return [min(range(len(programs)), key=lambda i: complexity(programs[i]))]
    return [random.Random(f"given {index}").randrange(len(programs))]


def load(path):
    data = ARCLoader(train=True).data
    items = [x for f in glob.glob(f"{path}/*.json") for x in json.load(open(f))]
    items.sort(key=lambda x: x["index"])
    for x in items:
        x["task"] = G.Task(list(zip(*data[x["index"]][:2])), cache=300)
        x["ids"] = [[G.encode(*a) for a in prog] for prog, _ in x["programs"]]
        x["prediction"] = np.array([k for _, k in x["programs"]])
    return items


def load_synthetic(path):
    """Tasks from make_tasks.py. Their grids come from tasks outside the solved set, so no fold sees held-out grids."""
    items = [x for f in sorted(glob.glob(f"{path}/*.json")) for x in json.load(open(f))]
    return [{"index": -1 - i, "task": G.Task(x["train"], cache=2), "programs": [(p, 0) for p in x["programs"]], "ids": [[G.encode(*a) for a in p] for p in x["programs"]]}
            for i, x in enumerate(items)]


def folds(items, k=5, seed=0):
    """Fold number per task, balanced over program length."""
    out = {}
    for depth in (1, 2):
        ids = [x["index"] for x in items if x["depth"] == depth]
        random.Random(seed).shuffle(ids)
        out.update({i: n % k for n, i in enumerate(ids)})
    return out


def evaluate(policy, x):
    lp = G.program_log_probs(policy, x["task"], x["ids"]).double().exp().numpy()
    votes = np.bincount(x["prediction"], lp)
    return {"index": x["index"], "depth": x["depth"], "p": float(lp.sum()), "top1": bool(votes.argmax() == x["correct_prediction"]),
            "effective": float(lp.sum() ** 2 / max((lp ** 2).sum(), 1e-300)), "n_programs": len(lp), "n_demos": len(x["task"].targets),
            "cost_first": x["cost_first"], "cost_total": x["cost_total"], "search_top1": x["search_top1"], "probs": [float(f"{v:.4g}") for v in lp]}


def uniform(x):
    """P(solve) when every masked action is equally likely."""
    task = x["task"]
    p, cache = 0.0, {}
    for prog in x["ids"]:
        if len(prog) == 1:
            p += 1 / task.start.n_actions()
        else:
            if prog[0] not in cache:
                s, _ = task.step(task.start, prog[0])
                cache[prog[0]] = 1 / task.start.n_actions() / s.n_actions()
            p += cache[prog[0]]
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["gfn", "gfn_demo", "bc", "bc_self"], default="gfn_demo")
    p.add_argument("--solutions", default="../data/rule_solutions")
    p.add_argument("--given", choices=["all", "random", "simplest"], default="all", help="solutions shown per training task")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--replay", type=int, default=1, help="replay batches per step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--explore", type=float, default=0.1)
    p.add_argument("--synthetic", help="folder with generated tasks, mixed half and half with the real ones")
    p.add_argument("--direction", action="store_true", help="add direction features")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    G.set_direction(a.direction)
    items = load(a.solutions)
    fold = folds(items)
    train = [x for x in items if fold[x["index"]] != a.fold]
    held = [x for x in items if fold[x["index"]] == a.fold]
    policy = G.Policy(items[0]["task"].start)
    z = list(policy.log_z.parameters())
    ids = {id(q) for q in z}
    opt = torch.optim.AdamW([{"params": [q for q in policy.parameters() if id(q) not in ids]}, {"params": z, "lr": 3 * a.lr}],
                            lr=a.lr, weight_decay=1e-2)
    synthetic = load_synthetic(a.synthetic) if a.synthetic else []
    for x in train + synthetic:
        x["given"] = [x["ids"][i] for i in pick_given(x["index"], [q for q, _ in x["programs"]], a.given)]
    replay_found = a.given != "all" and a.method in ("gfn_demo", "bc_self")

    def draw():
        k = a.batch // 2 if synthetic else 0
        return rng.choices(train, k=a.batch - k) + rng.choices(synthetic or [None], k=k)

    found = {x["index"]: {} for x in train + synthetic}  # own successes
    history, start = [], time.time()
    window = []
    for step in range(1, a.steps + 1):
        loss = 0.0
        if a.method != "bc":
            xs = draw()
            tasks = [x["task"] for x in xs]
            progs, log_pf, log_r = G.rollout(policy, tasks, explore=a.explore)
            if a.method != "bc_self":
                loss = loss + G.tb_loss(policy, tasks, log_pf, log_r).mean()
            for x, prog, r in zip(xs, progs, log_r.tolist()):
                window.append(r > G.LOG_REWARD_FAIL)
                if window[-1]:
                    found[x["index"]][tuple(prog)] = r
        if a.method == "gfn":
            pool = [x for x in train + synthetic if found[x["index"]]]
            xs = rng.choices(pool, k=a.batch) if pool else []
            progs = [list(rng.choice(list(found[x["index"]]))) for x in xs]
        else:
            xs = [x for _ in range(a.replay) for x in draw()]
            progs = [rng.choice(x["given"]) for x in xs]
            if replay_found:  # uniform over the distinct solutions known so far
                known = [list(dict.fromkeys([*map(tuple, x["given"]), *found[x["index"]]])) for x in xs]
                progs = [list(rng.choice(k)) for k in known]
        if xs:
            tasks = [x["task"] for x in xs]
            _, log_pf, log_r = G.rollout(policy, tasks, progs)
            assert (log_r > G.LOG_REWARD_FAIL).all()
            loss = loss + (-log_pf.mean() if a.method.startswith("bc") else G.tb_loss(policy, tasks, log_pf, log_r).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "seconds": round(time.time() - start), "loss": float(loss), "sampled_success": float(np.mean(window or [0])),
                   "train_tasks_found": sum(bool(found[x["index"]]) for x in train), "held": [evaluate(policy, x) for x in held]}
            if step == a.steps:
                row["found"] = {x["index"]: len(found[x["index"]]) for x in train}
                row["train"] = [evaluate(policy, x) for x in train]
                row["held_uniform"] = [uniform(x) for x in held]
            window = []
            history.append(row)
            json.dump({**vars(a), "history": history}, open(a.out, "w"))
            for d in (1, 2):
                q = [h["p"] for h in row["held"] if h["depth"] == d]
                print(a.method, a.fold, a.seed, step, row["seconds"], "s depth", d, "median P(solve)", f"{np.median(q):.2e}",
                      "loss", round(row["loss"], 1), "success", round(row["sampled_success"], 3), "found", row["train_tasks_found"], flush=True)
    torch.save(policy.state_dict(), a.out.replace(".json", ".pt"))


if __name__ == "__main__":
    main()
