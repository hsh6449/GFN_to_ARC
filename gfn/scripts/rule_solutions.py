"""
All shortest solving programs of the tasks that rule_search.py solved, in the raw action
space (rules that select the same cells are listed separately), with the cost of the search.

    python scripts/rule_solutions.py --results ../data/rule_search --shard 0/10 --out s0.json
"""
import argparse
import glob
import json

import rule_search as S
from arcle.loaders import ARCLoader

R = S.R


def search_cost(train, depth):
    """Grid operations the exhaustive search runs: until the first solution, and in total."""
    count, first, original = [0], [None], (R.apply, S.finish)

    def apply(*a):
        count[0] += 1
        return original[0](*a)

    def finish(*a):
        for x in original[1](*a):
            if first[0] is None:
                first[0] = count[0]
            yield x

    R.apply, S.finish = apply, finish
    try:
        S.search(train, [], depth, 10 ** 9)
    finally:
        R.apply, S.finish = original
    return first[0], count[0]


def solutions(train, tests, depth):
    """[(program, test predictions)]"""
    targets = [R.to_grid(o) for _, o in train]
    n = len(targets)
    colors = sorted({int(c) for t in targets for c in S.np.unique(t)})
    ops, grid_ops = R.operations(colors), list(R.grid_operations(colors))
    start = [R.to_grid(i) for i, _ in train] + [R.to_grid(i) for i in tests]
    if depth == 1:
        return [([a], [R.apply(g, *a, ops) for g in start[n:]]) for a in S.finish(start, targets, ops, grid_ops)]
    actions = list(S.grid_actions(start, targets, grid_ops))
    names = dict.fromkeys(r for g in start[:n] for r in R.selections(g))
    actions += [(op, r) for op in ops for r in names if R.allowed(op, r)]
    groups = {}
    for a in actions:
        new = [R.apply(g, *a, ops) for g in start]
        groups.setdefault(S.key(new), (new, []))[1].append(a)
    groups.pop(S.key(start), None)
    out = []
    for new, firsts in groups.values():
        if all(S.same(g, h) for g, h in zip(new[:n], start)):
            continue
        for last in S.finish(new, targets, ops, grid_ops):
            final = [R.apply(g, *last, ops) for g in new[n:]]
            out += [([a, last], final) for a in firsts]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--split", default="training")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    solved = [x for f in glob.glob(f"{a.results}/d2_{a.split}_*.json") for x in json.load(open(f)) if x["programs"]]
    solved.sort(key=lambda x: (x["depth"], x["seconds"], x["index"]))
    data = ARCLoader(train=a.split == "training").data
    out = []
    for x in solved[i::n]:
        ti, to, ei, eo = data[x["index"]][:4]
        train = list(zip(ti, to))
        found = solutions(train, ei, x["depth"])
        keys = {}
        rows = [(prog, keys.setdefault(S.key(final), len(keys))) for prog, final in found]
        answer = S.key([R.to_grid(o) for o in eo])
        first, total = search_cost(train, x["depth"])
        out.append({"index": x["index"], "id": x["id"], "depth": x["depth"], "search_top1": x["top1"], "programs": rows,
                    "correct_prediction": keys.get(answer), "cost_first": first, "cost_total": total, "seconds": x["seconds"]})
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
