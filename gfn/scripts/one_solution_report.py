"""Training tasks show one solution each: which method finds the rest? Output of train_rule_gfn.py --given (run from gfn/)."""
import glob
import json

import numpy as np

import train_rule_gfn as T

ITEMS = {x["index"]: x for f in glob.glob("../data/rule_solutions/*.json") for x in json.load(open(f))}
rng = np.random.default_rng(0)
METHODS = ("gfn_demo", "bc_self", "bc")


def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def kinds(x, given):
    """Per solution: 0 given, 1 same operations and same test prediction as the given one, 2 a different idea."""
    ops = [tuple(T.G.split_op(op)[0] for op, _ in p) for p, _ in x["programs"]]
    pred = [k for _, k in x["programs"]]
    return np.array([0 if i == given else 1 if ops[i] == ops[given] and pred[i] == pred[given] else 2 for i in range(len(ops))])


def metrics(x, probs, how):
    p = np.array(probs)
    k = kinds(x, T.pick_given(x["index"], [q for q, _ in x["programs"]], how)[0])
    hit = 1 - (1 - np.minimum(p, 1)) ** 100
    out = {"solve@100": 1 - (1 - min(p.sum(), 1)) ** 100, "distinct@100": hit.sum(), "found share@100": hit.mean(),
           "effective": p.sum() ** 2 / max((p ** 2).sum(), 1e-300)}
    pred = np.array([c for _, c in x["programs"]])
    out["predictions@100"] = sum(1 - (1 - min(p[pred == c].sum(), 1)) ** 100 for c in set(pred))
    for name, j in (("same idea", 1), ("other idea", 2)):
        out[name + " share@100"] = hit[k == j].mean() if (k == j).any() else np.nan
        out[name + " mass"] = p[k == j].sum() / max(p.sum(), 1e-300) if (k == j).any() else np.nan
    return out


def load(pattern):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"../data/rule_gfn/{pattern}.json"))]
    runs = [r["history"][-1] | {"n": r["steps"]} for r in runs if r["history"][-1]["step"] == r["steps"]]
    train = {}
    for r in runs:
        for x in r["train"]:
            train.setdefault(x["index"], []).append(x["probs"])
    return len(runs), {x["index"]: [x["probs"]] for r in runs for x in r["held"]}, train


for how in ("random", "simplest"):
    data = {m: load(f"one_{how}_{m}_[0-4]_0") for m in METHODS}
    print(f"\n==== one solution given: {how}; folds done", {m: d[0] for m, d in data.items()})
    for part, k in (("HELD-OUT", 1), ("TRAINING", 2)):
        ids = sorted(set.intersection(*[set(d[k]) for d in data.values()]))
        for depth in (1, 2):
            for few in (1, 2):
                q = [i for i in ids if ITEMS[i]["depth"] == depth and len(ITEMS[i]["programs"]) >= few]
                if not q:
                    continue
                m = {a: [{key: np.mean([metrics(ITEMS[i], p, how)[key] for p in data[a][k][i]]) for key in metrics(ITEMS[i], data[a][k][i][0], how)} for i in q] for a in METHODS}
                print(f" {part} {depth}-step, tasks with {few}+ solutions n={len(q)}   (" + " / ".join(METHODS) + ")")
                for key in m["bc"][0]:
                    if few == 1 and key != "solve@100":
                        continue
                    v = {a: np.array([z[key] for z in m[a]]) for a in METHODS}
                    ok = ~np.isnan(v["bc"])
                    print(f"   {key:22s} n={ok.sum():3d} " + " / ".join(f"{v[a][ok].mean():.3f}" for a in METHODS),
                          "| gfn-bc_self", ci(v["gfn_demo"][ok] - v["bc_self"][ok]), "| gfn-bc", ci(v["gfn_demo"][ok] - v["bc"][ok]))
