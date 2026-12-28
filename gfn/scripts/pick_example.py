"""
Which input should be labeled next? Start from one demonstration, ask for the output of one
more input at a time, and predict held-out inputs by a vote over the rules that still fit.

Ways to choose the next input
  disagree  where the predictions of the fitting rules disagree most (entropy of the vote)
  random    any input (average of --draws independent draws)
  objects   the input with the most objects (a choice that needs no rules)

Inputs
  real      the task's own demonstrations (tasks with 4 or more); one is held out
  rule      rotated and flipped inputs of the task, labeled by a reference rule: the simplest
            program that solves all demonstrations and the test pair. 10 to choose from, 4 held out

Rules that fit come from the exhaustive search (--run exact) or from samples of a policy that was
not trained on the task (--run both).

    python scripts/pick_example.py --inputs rule --run exact --shard 0/40 --out r.json
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
from arcle.loaders import ARCLoader

import hidden_demo as H

G, R, S, RS, T = H.G, H.R, H.S, H.RS, H.T
MAX_PROGRAMS = 300  # programs that vote (a random part if more fit)


def reference(x):
    """Simplest program that solves the demonstrations and predicts the test pair."""
    good = [p for p, k in x["programs"] if k == x["correct_prediction"]]
    return min(good, key=H.complexity) if good else None


def setup(kind, x, pairs, tests, rng):
    """(start pair, pool of pairs, held-out pairs) or None"""
    if kind == "real":
        if len(pairs) < 4:
            return None
        p = [(R.to_grid(a), R.to_grid(b)) for a, b in pairs]
        rng.shuffle(p)
        return p[0], p[2:], p[1:2]
    program = reference(x)
    if program is None:
        return None
    seen, out = set(), []
    for g in [a for a, _ in pairs] + list(tests):
        for k in range(4):
            for flip in (False, True):
                v = np.rot90(np.asarray(g), k)
                v = R.to_grid(np.ascontiguousarray(np.fliplr(v) if flip else v))
                if S.key([v]) not in seen:
                    seen.add(S.key([v]))
                    new = R.run(v, program, G.OPS)
                    if not S.same(new, v):
                        out.append((v, new))
    rng.shuffle(out)
    return (out[0], out[1:11], out[11:15]) if len(out) >= 15 else None


class Exact:
    def programs(self, train, rng):
        found = RS.solutions(train, [], 1) or RS.solutions(train, [], 2)
        found = [p for p, _ in found]
        return rng.sample(found, MAX_PROGRAMS) if len(found) > MAX_PROGRAMS else found


class Sampler:
    def __init__(self, run, fold, seed, samples=200):
        path = f"../data/rule_gfn/{run}_{fold}_{seed}"
        G.set_direction(json.load(open(path + ".json"))["direction"])
        self.state, self.net, self.samples = torch.load(path + ".pt"), None, samples

    def programs(self, train, rng):
        task = G.Task(train, cache=600)
        if self.net is None:
            self.net = G.Policy(task.start)
            self.net.load_state_dict(self.state)
        torch.manual_seed(rng.randrange(2 ** 31))
        with torch.no_grad():
            progs, _, log_r = G.rollout(self.net, [task] * self.samples)
        out = []
        for p, r in zip(progs, log_r.tolist()):
            if r > G.LOG_REWARD_FAIL:
                s, named = task.start, []
                for act in p:
                    named.append(s.named(act))
                    s, _ = task.step(s, act)
                out.append(named)
        return out


def votes(programs, grid):
    """Prediction -> number of programs."""
    out, cache = {}, {}
    for p in programs:
        k = json.dumps(p)
        if k not in cache:
            cache[k] = S.key([R.run(grid, p, G.OPS)])
        out[cache[k]] = out.get(cache[k], 0) + 1
    return out


def entropy(v):
    p = np.array(list(v.values()), float) / max(sum(v.values()), 1)
    return float(-(p * np.log(p)).sum()) if len(p) else 0.0


def evaluate(programs, held):
    """[accuracy of the vote, settled (every rule gives the right answer on every held-out input),
    number of fitting programs, mean top vote share]"""
    score, share, settled = [], [], bool(programs)
    for a, b in held:
        v = votes(programs, a)
        answer = S.key([b])
        top = [k for k, n in v.items() if n == max(v.values())]
        score.append((answer in top) / len(top) if top else 0.0)
        share.append(max(v.values()) / sum(v.values()) if v else 0.0)
        settled = settled and set(v) == {answer}
    return [float(np.mean(score)), float(settled), len(programs), float(np.mean(share))]


def episode(finder, start, pool, held, steps, draws, rng):
    memo = {}

    def fit(chosen):
        k = tuple(sorted(chosen))
        if k not in memo:
            r = random.Random(repr(k))
            programs = finder.programs([start] + [pool[i] for i in k], r)
            memo[k] = programs, evaluate(programs, held)
        return memo[k]

    order = [rng.sample(range(len(pool)), len(pool)) for _ in range(draws)]
    gain = lambda chosen, i: entropy(votes(fit(tuple(chosen))[0], pool[i][0]))
    size = [len(R.objects(a, "c8")) for a, _ in pool]
    start_entropy = [gain((), i) for i in range(len(pool))]
    out = {"disagreement": max(start_entropy), "random": [], "disagree": [], "objects": []}
    for d in range(draws):  # the random order also breaks ties of the other two
        for name in ("random", "disagree", "objects"):
            chosen, curve = [], [fit(())[1] + [None]]
            for _ in range(min(steps, len(pool))):
                left = [i for i in order[d] if i not in chosen]
                if name == "random":
                    i = left[0]
                elif name == "objects":
                    i = max(left, key=lambda j: size[j])
                else:
                    i = max(left, key=lambda j: round(gain(chosen, j), 9))
                asked = gain(chosen, i)  # disagreement on the chosen input before its answer is known
                chosen.append(i)
                curve.append(fit(tuple(chosen))[1] + [asked])
            out[name].append(curve)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", choices=["real", "rule"], default="rule")
    p.add_argument("--run", default="exact")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--starts", type=int, default=2)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    data = ARCLoader(train=True).data
    items = sorted((x for f in glob.glob("../data/rule_solutions/*.json") for x in json.load(open(f))), key=lambda x: x["index"])
    fold = T.folds(items)
    i, n = map(int, a.shard.split("/"))
    out, finders, begin = [], {}, time.time()
    for x in items[i::n]:
        t = data[x["index"]]
        for s in range(a.starts):
            rng = random.Random(1000 * x["index"] + s)
            made = setup(a.inputs, x, list(zip(*t[:2])), t[2], rng)
            if made is None:
                continue
            f = fold[x["index"]]
            if f not in finders:
                finders[f] = Exact() if a.run == "exact" else Sampler(a.run, f, a.seed)
            out.append({"index": x["index"], "depth": x["depth"], "start": s, "pool": len(made[1]), **episode(finders[f], *made, a.steps, a.draws, rng)})
            json.dump(out, open(a.out, "w"))
    print(a.inputs, a.run, a.shard, len(out), "episodes", round(time.time() - begin), "s", flush=True)


if __name__ == "__main__":
    main()
