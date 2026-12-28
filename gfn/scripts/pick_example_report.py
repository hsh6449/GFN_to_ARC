"""Ways of choosing the next example compared, from the output of pick_example.py (run from gfn/)."""
import glob
import json

import numpy as np

rng = np.random.default_rng(0)
ARMS, NAMES = ("random", "objects", "disagree"), ("accuracy", "settled", "programs", "share", "asked")


def ci(d, task):
    ids = np.unique(task)
    s, n = np.array([d[task == i].sum() for i in ids]), np.array([(task == i).sum() for i in ids])
    b = rng.integers(0, len(ids), (4000, len(ids)))
    lo, hi = np.percentile(s[b].sum(1) / n[b].sum(1), [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def value(x, arm, step, name):
    k = NAMES.index(name)
    return np.mean([c[step][k] for c in x[arm]])


def wait(x, arm):
    """Examples asked for until every fitting rule is right on every held-out input (4 = not within 3)."""
    return np.mean([next((k for k, p in enumerate(c) if p[1]), 4) for c in x[arm]])


gains = {}
for kind, run in (("rule", "exact"), ("rule", "both"), ("rule", "bcboth"), ("real", "exact")):
    rows = [x for f in glob.glob(f"../data/pick_example/{kind}_{run}_*.json") for x in json.load(open(f))]
    if not rows:
        continue
    split = [x for x in rows if x["disagreement"] > 1e-9]
    print(f"\n== {kind} inputs, {run}: {len(rows)} episodes / {len({x['index'] for x in rows})} tasks; rules disagree at the start in "
          f"{len(split)} ({len(split) / len(rows):.0%}) / {len({x['index'] for x in split})} tasks")
    for label, sub in (("DISAGREE AT START", split), ("all", rows)):
        print(" ", label)
        for step in range(4):
            q = [x for x in sub if step == 0 or x["pool"] > step]  # with every input asked, all ways are the same
            if not q:
                continue
            t = np.array([x["index"] for x in q])
            line = [f"    +{step} (n={len(q)}, tasks={len(set(t))})"]
            for name in ("accuracy", "settled"):
                m = {a: np.array([value(x, a, step, name) for x in q]) for a in ARMS}
                line.append(name + " " + "/".join(f"{m[a].mean():.3f}" for a in ARMS))
                if step:
                    line.append("dis-rand " + ci(m["disagree"] - m["random"], t) + " dis-obj " + ci(m["disagree"] - m["objects"], t))
            n = {a: np.mean([np.mean([c[step][2] == 0 for c in x[a]]) for x in q]) for a in ARMS}
            line.append("no rule found " + "/".join(f"{n[a]:.2f}" for a in ARMS))
            print(" | ".join(line))
        if kind == "rule":
            t = np.array([x["index"] for x in sub])
            w = {a: np.array([wait(x, a) for x in sub]) for a in ARMS}
            print("    examples until settled " + "/".join(f"{w[a].mean():.2f}" for a in ARMS), "dis-rand", ci(w["disagree"] - w["random"], t))
    gains[kind, run] = {(x["index"], x["start"]): x for x in rows}

if ("rule", "both") in gains and ("rule", "bcboth") in gains:
    a, b = gains["rule", "both"], gains["rule", "bcboth"]
    ks = sorted(set(a) & set(b))
    t = np.array([k[0] for k in ks])
    print("\nGFlowNet - imitation, same episodes, disagree arm")
    for step in (0, 1, 2, 3):
        print(f"  +{step}", *[f"{m} " + ci(np.array([value(a[k], "disagree", step, m) - value(b[k], "disagree", step, m) for k in ks]), t) for m in ("accuracy", "settled")])
