"""
Generate training tasks by running random programs on ARC input grids.

The grids come from training tasks that rule_search.py did NOT solve, so they never belong
to a fold of train_rule_gfn.py. Colors are permuted and the grids are flipped or rotated.
Operation families are drawn uniformly, so rare operations are as common as painting.

    python scripts/make_tasks.py --n 400 --seed 0 --out ../data/rule_synthetic/t0.json
"""
import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import rule_search as S
from arcle.loaders import ARCLoader

import rule_gfn as G

R = S.R
GRID_OPS = list(R.GRID_OPERATIONS)
SMALL_VALUES = [p for p in R.PROPERTIES if p not in ("size", "shape", "color")]


def base_grids(inputs, rng):
    """3 to 5 input grids of one task, with one shared color permutation and one symmetry."""
    perm = list(range(1, 10))
    rng.shuffle(perm)
    perm = np.array([0] + perm, dtype=np.int8)
    k, flip = rng.randrange(4), rng.random() < 0.5
    out = [np.rot90(perm[np.asarray(g)], k) for g in rng.sample(inputs, min(len(inputs), rng.randint(3, 5)))]
    return [R.to_grid(np.ascontiguousarray(np.fliplr(g) if flip else g)) for g in out]


def random_action(grids, rng):
    family = rng.choice(G.FAMILIES)
    if family == G.PAINT_BY:
        mode, prop = rng.choice(R.OBJECT_MODES), rng.choice(R.PROPERTIES)
        values = sorted({p[prop] for g in grids for _, p in R.properties(g, mode)})
        if not 1 < len(values) <= 6:
            return None
        colors = [rng.randint(1, 9) for _ in values]
        return (R.table_name(dict(zip(values, colors))), f"{mode}.{prop}") if len(set(colors)) > 1 else None
    op = G.join_op(family, rng.randint(0, 9) if family.endswith("_c") else None)
    if op in R.GRID_OPERATIONS:
        return op, "grid"
    common = set.intersection(*(set(R.selections(g)) for g in grids))
    rules = sorted(r for r in common if R.allowed(op, r))
    return (op, rng.choice(rules)) if rules else None


def run(grids, action):
    """Result of an action, or None if it leaves some grid unchanged or erases everything."""
    new = [R.apply(g, *action, G.OPS) for g in grids]
    if any(S.same(a, b) for a, b in zip(grids, new)) or any(len(np.unique(g)) == 1 and g.size > 1 for g in new):
        return None
    return new


def one_step(state, targets):
    colors = sorted({int(c) for t in targets for c in np.unique(t)})
    return list(S.finish(state, targets, R.operations(colors), list(R.grid_operations(colors))))


def same_effect(action, grids):
    """The action under every rule name that selects the same cells."""
    op, rule = action
    if rule == "grid" or op.startswith("paint_by") or rule == "all":
        return [action]
    masks = [R.selections(g)[rule] for g in grids]
    names = [r for r in R.selections(grids[0]) if R.allowed(op, r) and r != "all" and
             all(np.array_equal(R.selections(g).get(r), m) for g, m in zip(grids, masks))]
    return [(op, r) for r in names]


def make(inputs, length, rng):
    """One task as (train pairs, programs), or None if the draw is not usable."""
    start = base_grids(inputs, rng)
    first = random_action(start, rng)
    middle = first and run(start, first)
    if not middle:
        return None
    if length == 1:
        targets = middle
        programs = [[a] for a in one_step(start, targets)]
    else:
        second = random_action(middle, rng)
        targets = second and run(middle, second)
        if not targets or any(S.same(a, b) for a, b in zip(start, targets)) or one_step(start, targets):
            return None  # not solvable, or solvable with one action
        programs = [[a, b] for a in same_effect(first, start) for b in one_step(middle, targets)]
    train = [(a.tolist(), b.tolist()) for a, b in zip(start, targets)]
    task = G.Task(train, cache=64)
    programs = [p for p in programs if task.allows([G.encode(*a) for a in p])]
    return {"train": train, "programs": programs[:200], "length": length} if programs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--solutions", default="../data/rule_solutions")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rng = random.Random(a.seed)
    solved = {x["index"] for f in glob.glob(f"{a.solutions}/*.json") for x in json.load(open(f))}
    pool = [t[0] for i, t in enumerate(ARCLoader(train=True).data)
            if i not in solved and len(t[0]) >= 2 and max(max(np.shape(g)) for g in t[0]) <= 20]
    out, tries = [], 0
    while len(out) < a.n:
        tries += 1
        task = make(rng.choice(pool), 1 if len(out) % 3 == 0 else 2, rng)
        if task:
            out.append(task)
    json.dump(out, open(a.out, "w"))
    print("pool", len(pool), "made", len(out), "tries", tries)


if __name__ == "__main__":
    main()
