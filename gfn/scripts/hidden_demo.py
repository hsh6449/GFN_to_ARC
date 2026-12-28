"""
Does a vote over all rules that fit the visible demonstrations predict a hidden one better
than a single rule? Test pairs are never used.

For each solved task some demonstrations are hidden. Programs are found from the visible
ones and applied to the hidden inputs.
  exact   every shortest program that fits (exhaustive search, up to 2 actions)
  policy  programs sampled from policies that were not trained on the task

    python scripts/hidden_demo.py exact --shard 0/10 --out ../data/hidden_demo/exact_0.json
    python scripts/hidden_demo.py policy --run both --seed 0 --fold 0 --out ../data/hidden_demo/both_0_0.json
"""
import argparse
import glob
import itertools
import json
import os
import random
import time

import torch
from arcle.loaders import ARCLoader

import rule_solutions as RS
import train_rule_gfn as T

G, R, S = T.G, RS.R, RS.S


def conditions(pairs, index):
    """Visible subsets: all but one demo, exactly one demo, and up to three pairs of demos."""
    n = len(pairs)
    out = {tuple(i for i in range(n) if i != h) for h in range(n)} | {(i,) for i in range(n)}
    two = list(itertools.combinations(range(n), 2))
    out |= set(random.Random(index).sample(two, min(3, len(two)))) if n > 2 else set()
    return sorted(v for v in out if 0 < len(v) < n)


def tasks():
    data = ARCLoader(train=True).data
    items = [x for f in glob.glob("../data/rule_solutions/*.json") for x in json.load(open(f))]
    items.sort(key=lambda x: x["index"])
    return [(x["index"], x["depth"], list(zip(*data[x["index"]][:2]))) for x in items]


def complexity(program):
    """Description length proxy for picking one program: table entries, then name length."""
    return sum(op.count(":") for op, _ in program), sum(len(rule) for _, rule in program)


def summarize(rows, hidden):
    """rows: [(program, predictions, weight)] -> votes per prediction, and the answers of single programs."""
    keys, votes, kinds, by_cost = {}, [], [], {}
    answer = S.key([R.to_grid(o) for _, o in hidden])
    for program, final, w in rows:
        k = keys.setdefault(S.key(final), len(keys))
        if k == len(votes):
            votes.append(0.0)
        votes[k] += w
        kinds.append(k)
        cost = (k, *complexity(program))
        by_cost[cost] = by_cost.get(cost, 0.0) + w
    out = {"votes": votes, "correct": keys.get(answer), "n": len(rows),
           "by_cost": [[*c, w] for c, w in by_cost.items()]}  # (prediction, table entries, name length, votes)
    if rows:
        out["first"] = kinds[0]
        out["simplest"] = kinds[min(range(len(rows)), key=lambda i: complexity(rows[i][0]))]
        out["heaviest"] = kinds[max(range(len(rows)), key=lambda i: rows[i][2])]
    return out


def exact(a, items):
    i, n = map(int, a.shard.split("/"))
    todo = [(x, v) for x in items for v in conditions(x[2], x[0])]
    out = []
    for (index, depth, pairs), visible in todo[i::n]:
        start = time.time()
        train, hidden = [pairs[j] for j in visible], [p for j, p in enumerate(pairs) if j not in visible]
        inputs = [g for g, _ in hidden]
        length = 1
        found = RS.solutions(train, inputs, 1)
        if not found:
            length, found = 2, RS.solutions(train, inputs, 2)
        out.append({"index": index, "depth": depth, "visible": visible, "n_demos": len(pairs), "length": length,
                    **summarize([(p, f, 1.0) for p, f in found], hidden), "seconds": round(time.time() - start, 2)})
        json.dump(out, open(a.out, "w"))
    print(a.shard, len(out), "conditions", round(sum(x["seconds"] for x in out)), "s", flush=True)


def policy(a, items):
    run = json.load(open(f"../data/rule_gfn/{a.run}_{a.fold}_{a.seed}.json"))
    G.set_direction(run["direction"])
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    fold = T.folds([{"index": x[0], "depth": x[1]} for x in items])
    net, out = None, []
    for index, depth, pairs in items:
        if fold[index] != a.fold:
            continue
        for visible in conditions(pairs, index):
            hidden = [p for j, p in enumerate(pairs) if j not in visible]
            task = G.Task([pairs[j] for j in visible], cache=600)
            if net is None:
                net = G.Policy(task.start)
                net.load_state_dict(torch.load(f"../data/rule_gfn/{a.run}_{a.fold}_{a.seed}.pt"))
            with torch.no_grad():
                programs, log_pf, log_r = G.rollout(net, [task] * a.samples)
            rows, best = [], {}
            for p, lp, r in zip(programs, log_pf.tolist(), log_r.tolist()):
                if r <= G.LOG_REWARD_FAIL:
                    continue
                k = tuple(p)
                if k not in best:
                    s, named = task.start, []
                    for act in p:
                        named.append(s.named(act))
                        s, _ = task.step(s, act)
                    best[k] = (named, [R.run(g, named, G.OPS) for g, _ in hidden], lp)
                rows.append(best[k])
            res = summarize([(p, f, 1.0) for p, f, _ in rows], hidden)
            if rows:  # the single program the policy finds most likely
                order = list(dict.fromkeys(S.key(f) for _, f, _ in rows))  # same numbering as in summarize
                res["heaviest"] = order.index(S.key(max(rows, key=lambda x: x[2])[1]))
            out.append({"index": index, "depth": depth, "visible": visible, "n_demos": len(pairs), "samples": a.samples, **res})
    json.dump(out, open(a.out, "w"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["exact", "policy"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--run", default="both")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    (exact if a.mode == "exact" else policy)(a, tasks())


if __name__ == "__main__":
    main()
