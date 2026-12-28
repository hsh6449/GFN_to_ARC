"""
Exhaustive search over short rule-based programs, as an upper bound for what a policy
over the same actions could solve.

A state is the tuple of all demonstration grids (plus the test inputs); each action is
applied to every grid at once. Test outputs are only used for scoring.

    python scripts/rule_search.py --depth 2 --shard 0/5 --out r0.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from arcle.loaders import ARCLoader

import rules as R


args_no_filter = False


def same(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def key(grids):
    return tuple((g.shape, g.tobytes()) for g in grids)


def grouped_actions(g, ops):
    """Actions on grid g, grouped by (operation, mask) so equal masks run once."""
    groups = {}
    for rule, m in R.selections(g).items():
        groups.setdefault(m.tobytes(), []).append(rule)
    for names in groups.values():
        for op in ops:
            use = [r for r in names if R.allowed(op, r)]
            if use:
                # whole-grid transforms may change the shape, so "all" is run separately
                if op in R.WHOLE and "all" in use:
                    yield op, ["all"]
                    use = [r for r in use if r != "all"]
                if use:
                    yield op, use


def grid_actions(state, targets, grid_ops):
    """Actions that do not depend on a selected region."""
    for op in grid_ops:
        yield op, "grid"
    for rule, table in R.fit_paint_by(state[:len(targets)], targets) if targets else ():
        yield R.table_name(table), rule


def expand(state, targets, ops, grid_ops):
    """Distinct successor states with the first action that reaches each."""
    seen = {key(state)}
    for action in grid_actions(state, targets, grid_ops):
        new = [R.apply(g, *action, ops) for g in state]
        k = key(new)
        if k not in seen:
            seen.add(k)
            yield new, action
    rules = {}
    for g in state[:len(targets)]:
        rules.update(dict.fromkeys(R.selections(g)))
    # rules that pick the same cells on every grid are the same action
    distinct = {}
    for r in rules:
        masks = tuple(m.tobytes() if (m := R.selections(g).get(r)) is not None else b"" for g in state)
        distinct.setdefault((masks, r == "all"), []).append(r)
    for names in distinct.values():
        for op in ops:
            rule = next((r for r in names if R.allowed(op, r)), None)
            if rule is None:
                continue
            new = [R.apply(g, op, rule, ops) for g in state]
            k = key(new)
            if k not in seen:
                seen.add(k)
                yield new, (op, rule)


def possible_ops(g, t, ops):
    """
    Drop operations that cannot turn g into t in one step. Only necessary conditions,
    so no solution is lost.
    """
    if g.shape != t.shape:
        keep = set()
        if t.shape[0] <= g.shape[0] and t.shape[1] <= g.shape[1]:
            keep |= {"crop", "crop_only"}
        if t.shape == g.shape[::-1]:
            keep |= set(R.WHOLE)
        if t.shape == (1, 1):
            keep.add("one_cell")
        return [op for op in ops if op in keep]
    diff = g != t
    if not diff.any():
        return list(ops)
    only_background = (g[diff] == R.background(g)).all()
    new_colors = set(np.unique(t[diff]).tolist())
    same_counts = np.array_equal(np.bincount(g.ravel(), minlength=10), np.bincount(t.ravel(), minlength=10))
    only_erased = (t[diff] == R.background(g)).all()
    keep = []
    for op in ops:
        color = op.rsplit("_", 1)[-1]
        if color.isdigit() and op.startswith(("paint", "ring", "connect", "outline")):
            ok = new_colors == {int(color)} and (only_background or op.startswith(("paint", "outline")))
        elif op.startswith(("ray", "connect", "fill_boxes")):
            ok = only_background
        elif op.startswith(("move", "slide")) or op in R.WHOLE:
            ok = same_counts
        else:
            ok = (op == "crop_only" and only_erased) or (op == "one_cell" and t.shape == (1, 1))
        if ok:
            keep.append(op)
    return keep


def finish(state, targets, ops, grid_ops):
    """One last action that turns every demonstration into its target."""
    n = len(targets)
    g, t = state[0], targets[0]
    # Coloring objects never touches background; "cell_color" is a pure color mapping
    paintable = args_no_filter or (g.shape == t.shape and (
        not (g[g != t] == R.background(g)).any() or len({(a, b) for a, b in zip(g.flat, t.flat)}) == len(np.unique(g))))
    for action in grid_actions(state, targets if paintable else (), grid_ops):
        if all(same(R.apply(g, *action, ops), t) for g, t in zip(state, targets)):
            yield action
    final_ops = possible_ops(g, t, ops)
    for op, names in grouped_actions(state[0], final_ops) if final_ops else ():
        if not same(R.apply(state[0], op, names[0], ops), targets[0]):
            continue
        for rule in names:
            if all(same(R.apply(state[i], op, rule, ops), targets[i]) for i in range(1, n)):
                yield (op, rule)


def distance(state, targets):
    return sum(1.0 if g.shape != t.shape else float((g != t).mean()) for g, t in zip(state, targets))


def search(train, test_inputs, depth, beam):
    """All programs of the smallest length that solve every demonstration."""
    targets = [R.to_grid(o) for _, o in train]
    colors = sorted({int(c) for t in targets for c in np.unique(t)})
    ops = R.operations(colors)
    grid_ops = list(R.grid_operations(colors))
    n = len(targets)
    layer = [([R.to_grid(i) for i, _ in train] + [R.to_grid(i) for i in test_inputs], [])]
    seen = {key(layer[0][0])}
    cut = False
    for d in range(1, depth + 1):
        found = []
        for state, program in layer:
            for action in finish(state, targets, ops, grid_ops):
                final = [R.apply(g, *action, ops) for g in state[n:]]
                found.append((program + [action], final))
        if found or d == depth:
            return found, d, cut
        new_layer = []
        for state, program in layer:
            for new, action in expand(state, targets, ops, grid_ops):
                k = key(new)
                if k not in seen:
                    seen.add(k)
                    new_layer.append((new, program + [action]))
        if len(new_layer) > beam:
            cut = True
            new_layer.sort(key=lambda x: distance(x[0], targets))
            new_layer = new_layer[:beam]
        layer = new_layer
    return [], depth, cut


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--beam", type=int, default=10 ** 9, help="states kept per layer")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--split", choices=["training", "evaluation"], default="training")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--indices", help="JSON list of task indices to run instead of all")
    parser.add_argument("--no_filter", action="store_true", help="check every last action (slow)")
    parser.add_argument("--out")
    a = parser.parse_args()
    if a.no_filter:
        global possible_ops, args_no_filter
        args_no_filter = True
        possible_ops = lambda g, t, ops: list(ops)
    i, n = map(int, a.shard.split("/"))
    data = ARCLoader(train=a.split == "training").data[:a.limit]
    indices = json.load(open(a.indices)) if a.indices else range(len(data))
    results = []
    for index in indices[i::n]:
        ti, to, ei, eo = data[index][:4]
        start = time.time()
        found, d, cut = search(list(zip(ti, to)), ei, a.depth, a.beam)
        # vote over programs: the most common prediction for the test inputs first
        votes = {}
        for program, final in found:
            votes.setdefault(key(final), []).append((program, final))
        ranked = sorted(votes.values(), key=len, reverse=True)
        ok = [all(same(g, R.to_grid(o)) for g, o in zip(v[0][1], eo)) for v in ranked]
        results.append({
            "index": index, "id": data[index][4].get("id"), "depth": d if found else None, "cut": cut,
            "programs": len(found), "predictions": len(ranked),
            "top1": bool(ok[:1] and ok[0]), "top2": any(ok[:2]), "any": any(ok),
            "example": ranked[ok.index(True) if any(ok) else 0][0][0] if ranked else None,
            "rules_used": sorted({tuple(r for _, r in p) for p, _ in found})[:300],
            "seconds": round(time.time() - start, 2),
        })
        if a.out:
            with open(a.out, "w") as f:
                json.dump(results, f)
    print(a.shard, "demos solved", sum(r["programs"] > 0 for r in results), "test top1",
          sum(r["top1"] for r in results), "of", len(results), "seconds", round(sum(r["seconds"] for r in results)))


if __name__ == "__main__":
    main()
